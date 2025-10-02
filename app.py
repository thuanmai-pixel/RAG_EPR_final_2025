from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import weaviate
from weaviate.classes.init import Auth
from llama_index.vector_stores.weaviate import WeaviateVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexAutoRetriever, VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.openai import OpenAI
from llama_index.core import QueryBundle
from llama_index.core.vector_stores.types import VectorStoreInfo, MetadataInfo
from llama_index.core.prompts import PromptTemplate
import re
from difflib import SequenceMatcher
import json
from dotenv import load_dotenv
from typing import Optional, Dict, List, Tuple  
import openai
import numpy as np
import logging
# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static')
CORS(app, resources={
    r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Global variables for the retriever and query engine
retriever = None
query_engine = None
openai_client = None

class FAQSystem:
    def __init__(self):
        self._setup_faq_system()
    
    def _setup_faq_system(self):
        """Setup FAQ system by loading from JSON file."""
        try:
            # Load FAQ from JSON file
            with open('faq.json', 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                
            # Handle different JSON structures
            if isinstance(raw_data, dict) and 'meta' in raw_data:
                # Your structure: {"meta": [{"Câu hỏi": "...", "Trả lời": "..."}]}
                self.faq_data = raw_data['meta']
                logger.info(f"Loaded {len(self.faq_data)} FAQ items from faq.json (meta structure)")
            elif isinstance(raw_data, list):
                # Direct list structure: [{"question": "...", "answer": "..."}] or [{"Câu hỏi": "...", "Trả lời": "..."}]
                self.faq_data = raw_data
                logger.info(f"Loaded {len(self.faq_data)} FAQ items from faq.json (list structure)")
            else:
                logger.error("Unsupported FAQ JSON structure")
                self.faq_data = []
                
        except FileNotFoundError:
            logger.error("faq.json file not found!")
            self.faq_data = []
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing faq.json: {e}")
            self.faq_data = []
        except Exception as e:
            logger.error(f"Error loading faq.json: {e}")
            self.faq_data = []

    def _find_best_faq_match_with_gpt(self, user_query: str) -> Optional[Dict]:
        """Use GPT to intelligently match user query with FAQ questions."""
        if not self.faq_data or not openai_client:
            return None
            
        try:
            # PRepare the FAQ questions list for GPT
            faq_questions_list = []
            for i, faq_item in enumerate(self.faq_data):
                faq_question = faq_item.get('Câu hỏi') or faq_item.get('question')
                if faq_question:
                    faq_questions_list.append(f"{i+1}. {faq_question}")
            
            if not faq_questions_list:
                return None
            
            # Create the matching prompt with very strict instructions
            matching_prompt = f"""Bạn là chuyên gia pháp lý môi trường. Tìm câu hỏi FAQ khớp nhất với câu hỏi người dùng.

Câu hỏi: "{user_query}"

FAQ:
{chr(10).join(faq_questions_list)}

So sánh chủ đề, ý nghĩa, ngữ cảnh pháp lý. 

Ví dụ phân tích:
- "ai có trách nhiệm tái chế" → khớp với "Các đối tượng nào phải thực hiện trách nhiệm tái chế" 
- "doanh nghiệp cung cấp nguyên liệu có trách nhiệm tái chế không" → khớp với "Các đối tượng nào phải thực hiện trách nhiệm tái chế"
- "khi nào thực hiện" → khớp với "Khi nào nhà sản xuất... phải thực hiện"

QUAN TRỌNG: 
- Nếu tìm thấy câu hỏi liên quan ≥70%: trả lời SỐ (1,2,3...)
- Nếu không tìm thấy: trả lời "0"

CHỈ TRẢ LỜI MỘT SỐ:"""

            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": matching_prompt}],
                max_tokens=5,  # Very restrictive token limit
                temperature=0
            )
            
            result = response.choices[0].message.content.strip()
            logger.info(f"GPT FAQ matching result: '{result}' for query: {user_query[:100]}...")
            
            # Extract number from result even if GPT adds extra text
            import re
            number_match = re.search(r'\b(\d+)\b', result)
            if number_match:
                match_index = int(number_match.group(1))
                logger.info(f"Extracted match index: {match_index}")
                
                if 1 <= match_index <= len(self.faq_data):
                    matched_faq = self.faq_data[match_index - 1]  # Convert to 0-based index
                    faq_question = matched_faq.get('Câu hỏi') or matched_faq.get('question')
                    faq_answer = matched_faq.get('Trả lời') or matched_faq.get('answer')
                    
                    if faq_question and faq_answer:
                        return {
                            'question': faq_question,
                            'answer': faq_answer,
                            'match_index': match_index
                        }
                elif match_index == 0:
                    logger.info("GPT determined no suitable FAQ match found")
                    return None
                else:
                    logger.warning(f"GPT returned invalid index: {match_index}")
                    return None
            else:
                logger.error(f"Could not extract number from GPT result: '{result}'")
                return None
                
        except Exception as e:
            logger.error(f"Error in GPT FAQ matching: {e}")
            return None
        
        return None

    def handle_faq_query(self, question: str) -> Optional[Dict]:
        """Handle FAQ queries using GPT-based intelligent matching."""
        if not self.faq_data:
            logger.info("No FAQ data available")
            return None
            
        # Use GPT for intelligent matching
        matched_faq = self._find_best_faq_match_with_gpt(question)
        
        if matched_faq:
            logger.info(f"GPT FAQ match found (index {matched_faq['match_index']}): {matched_faq['question'][:100]}...")
            
            return {
                'answer': matched_faq['answer'],
                'sources': [{"source": "Nghị định số 08/2022/NĐ-CP"}],  # Simple source format for FAQ
                'query': question,
                'num_sources': 1,
                'is_faq': True,
                'matched_question': matched_faq['question'],
                'matching_method': 'gpt_intelligent_matching',
                'match_index': matched_faq['match_index']
            }
        else:
            logger.info("No suitable FAQ match found by GPT")
            return None

class PDFCatalogSystem:
    def __init__(self):
        self._setup_pdf_catalog()
    
    def _setup_pdf_catalog(self):
        """Setup PDF catalog system by loading from JSON file."""
        try:
            # Load PDF catalog from JSON file
            with open('pdf_catalog.json', 'r', encoding='utf-8') as f:
                self.pdf_catalog = json.load(f)
            logger.info(f"Loaded {len(self.pdf_catalog)} documents from pdf_catalog.json")
        except FileNotFoundError:
            logger.error("pdf_catalog.json file not found!")
            self.pdf_catalog = {}
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing pdf_catalog.json: {e}")
            self.pdf_catalog = {}
        except Exception as e:
            logger.error(f"Error loading pdf_catalog.json: {e}")
            self.pdf_catalog = {}

    def _calculate_similarity_score(self, query_lower: str, query_words: List[str], doc_info: Dict) -> float:
        """Calculate similarity score between query and document with Roman numeral support."""
        score = 0.0
        
        # Title similarity (high weight)
        title_similarity = SequenceMatcher(None, query_lower, doc_info["title"].lower()).ratio()
        score += title_similarity * 0.4
        
        # Category exact match (high weight) - case insensitive
        if any(cat in query_lower for cat in ["phụ lục", "biểu mẫu", "danh mục", 'mẫu đơn', 'đơn mẫu']):
            if doc_info["category"].lower() in query_lower:
                score += 0.3
        
        # Keywords matching (high weight)
        keyword_matches = 0
        for keyword in doc_info["keywords"]:
            if keyword.lower() in query_lower:
                keyword_matches += 1
            # Check partial matches
            for qword in query_words:
                if qword in keyword.lower() or keyword.lower() in qword:
                    keyword_matches += 0.5
        
        keyword_score = min(keyword_matches / len(doc_info["keywords"]), 1.0)
        score += keyword_score * 0.3
        
        # Description similarity (medium weight)
        desc_similarity = SequenceMatcher(None, query_lower, doc_info["description"].lower()).ratio()
        score += desc_similarity * 0.2
        
        # Enhanced Roman numeral and Arabic number matching for up to 50 documents
        doc_roman = doc_info.get("roman_index", "").upper()
        
        # Extended mapping for Arabic to Roman (supports up to 50)
        arabic_to_roman = {
            "1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
            "6": "VI", "7": "VII", "8": "VIII", "9": "IX", "10": "X",
            "11": "XI", "12": "XII", "13": "XIII", "14": "XIV", "15": "XV",
            "16": "XVI", "17": "XVII", "18": "XVIII", "19": "XIX", "20": "XX",
            "21": "XXI", "22": "XXII", "23": "XXIII", "24": "XXIV", "25": "XXV",
            "26": "XXVI", "27": "XXVII", "28": "XXVIII", "29": "XXIX", "30": "XXX",
            "31": "XXXI", "32": "XXXII", "33": "XXXIII", "34": "XXXIV", "35": "XXXV",
            "36": "XXXVI", "37": "XXXVII", "38": "XXXVIII", "39": "XXXIX", "40": "XL",
            "41": "XLI", "42": "XLII", "43": "XLIII", "44": "XLIV", "45": "XLV",
            "46": "XLVI", "47": "XLVII", "48": "XLVIII", "49": "XLIX", "50": "L"
        }
        
        # Create reverse mapping
        roman_to_arabic = {v: k for k, v in arabic_to_roman.items()}
        
        # Extended Roman numeral pattern (supports up to 50)
        roman_pattern = r'\b(XL|L?X{0,3}IX|L?X{0,3}IV|L?X{0,3}V?I{0,3})\b'
        roman_matches = re.findall(roman_pattern, query_lower.upper())
        
        # Check for Arabic number matches (1-50)
        arabic_pattern = r'\b([1-9]|[1-4][0-9]|50)\b'
        arabic_matches = re.findall(arabic_pattern, query_lower)
        
        # Bonus for exact Roman numeral match
        if roman_matches and doc_roman:
            for roman in roman_matches:
                if roman.upper() == doc_roman:
                    score += 0.2  # High bonus for exact Roman match
                    break
        
        # Bonus for Arabic number that converts to Roman match
        if arabic_matches and doc_roman:
            for arabic in arabic_matches:
                if arabic_to_roman.get(arabic) == doc_roman:
                    score += 0.2  # High bonus for Arabic-to-Roman match
                    break
        
        # Additional check for direct text matching like "phụ lục 1" with "phụ lục I"
        if "phụ lục" in query_lower and doc_roman:
            # Extract number/roman from query after "phụ lục"
            after_phu_luc = query_lower.split("phụ lục")[-1].strip()
            if after_phu_luc:
                # Check if it's just a number or roman
                clean_after = re.sub(r'[^a-zA-Z0-9]', '', after_phu_luc)
                if clean_after == doc_roman.lower() or clean_after == roman_to_arabic.get(doc_roman, ""):
                    score += 0.3  # Very high bonus for direct appendix match
        
        return min(score, 1.0)

    def _check_document_request(self, question: str) -> Optional[List[Tuple[str, Dict, float]]]:
        """Check if the question is asking for a specific document/form."""
        question_lower = question.lower()
        
        # Keywords that indicate document request
        document_keywords = ["phụ lục", "biểu mẫu", "danh mục", "mẫu đơn", "đơn mẫu"]
        
        # Check if query contains document-related keywords
        if any(keyword in question_lower for keyword in document_keywords):
            logger.info(f"Document request detected with keywords: {[kw for kw in document_keywords if kw in question_lower]}")
            # Search in document catalog with lower threshold
            matches = self.search_documents(question, threshold=0.15)
            logger.info(f"Found {len(matches)} document matches")
            if matches:
                # Print top matches for debugging
                for i, (doc_id, doc_info, score) in enumerate(matches[:3]):
                    logger.info(f"  {i+1}. {doc_id}: {score:.3f} - {doc_info['title'][:100]}...")
                return matches
        
        return None

    def search_documents(self, query: str, threshold: float = 0.15) -> List[Tuple[str, Dict, float]]:
        """Search for documents using similarity scoring."""
        query_lower = query.lower()
        query_words = query_lower.split()
        
        matches = []
        for doc_id, doc_info in self.pdf_catalog.items():
            score = self._calculate_similarity_score(query_lower, query_words, doc_info)
            if score >= threshold:
                matches.append((doc_id, doc_info, score))
        
        # Sort by score descending
        matches.sort(key=lambda x: x[2], reverse=True)
        return matches

    def handle_pdf_catalog_query(self, question: str) -> Optional[Dict]:
        """Handle PDF catalog queries using advanced similarity scoring."""
        matches = self._check_document_request(question)
        if matches:
            # Get the best match
            doc_id, doc_match, score = matches[0]
            logger.info(f"Best PDF match: {doc_id} with score {score:.3f}")
            
            answer = f"📄 **{doc_match['title']}**\n\n"
            answer += f"📋 **Mô tả:** {doc_match['description']}\n\n"
            answer += f"📂 **File:** `{doc_match['file_path']}`\n\n"
            answer += f"⚖️ **Căn cứ pháp lý:** {doc_match['law_source']}\n\n"
            
            if doc_match.get('related_articles'):
                answer += f"📖 **Điều khoản liên quan:** {', '.join(doc_match['related_articles'])}\n\n"
            
            answer += f"💡 **Hướng dẫn:** Bạn có thể tải file PDF từ đường dẫn trên để sử dụng biểu mẫu này."
            
            return {
                'answer': answer,
                'sources': [{"source": doc_match["law_source"], "file_path": doc_match["file_path"]}],
                'query': question,
                'num_sources': 1,
                'is_pdf_catalog': True,
                'document_info': doc_match,
                'similarity_score': score
            }
        return None

class AppInfoSystem:
    def __init__(self):
        self._setup_app_info_system()
    
    def _setup_app_info_system(self):
        """Setup app information system."""
        self.app_info = {
            "hướng dẫn sử dụng": {
                "question": "Hướng dẫn sử dụng ứng dụng",
                "answer": "Ứng dụng Trợ lý Pháp lý AI giúp bạn tra cứu thông tin pháp luật về bảo vệ môi trường Việt Nam:\n\n"
                         "🔍 **Cách sử dụng:**\n"
                         "• Đặt câu hỏi bằng tiếng Việt về các vấn đề pháp lý môi trường\n"
                         "• Tìm kiếm điều luật, quy định cụ thể\n"
                         "• Hệ thống sẽ tìm kiếm trong cơ sở dữ liệu pháp luật và đưa ra câu trả lời chính xác\n"
            },
            "tính năng": {
                "question": "Các tính năng của ứng dụng",
                "answer": "🔧 **Tính năng chính:**\n\n"
                         "1. **Tra cứu pháp luật thông minh:** Sử dụng AI để hiểu câu hỏi và tìm thông tin chính xác\n"
                         "2. **Tìm kiếm điều luật nhanh:** Tra cứu nhanh các điều, chương, mục trong luật\n"
                         "3. **Nguồn tham khảo:** Luôn cung cấp nguồn gốc thông tin và chi tiết điều luật\n"
                         "4. **Trả lời bằng tiếng Việt:** Giao diện và câu trả lời hoàn toàn bằng tiếng Việt\n"
            },
            "liên hệ hỗ trợ": {
                "question": "Thông tin liên hệ và hỗ trợ",
                "answer": "📞 **Hỗ trợ kỹ thuật:**\n\n"
                         "• Email: support@legalai.vn\n"
                         "• Website: www.legalai.vn\n\n"
                         "📝 **Góp ý cải thiện:**\n"
                         "• Báo lỗi thông tin không chính xác\n"
                         "• Đề xuất thêm tính năng mới\n"
                         "• Phản hồi về trải nghiệm sử dụng\n"
                         "• Yêu cầu thêm văn bản pháp luật mới"
            },
            "thông tin app": {
                "question": "Bạn là ai? Ứng dụng này làm gì?",
                "answer": "**Tôi là App tra cứu văn bản pháp lý về Bảo vệ Môi trường**\n\n"
                         "Tôi là trợ lý AI chuyên hỗ trợ tra cứu các văn bản pháp luật liên quan đến bảo vệ môi trường tại Việt Nam.\n\n"
                         "🔍 **Tôi có thể giúp bạn:**\n"
                         "• Tra cứu các điều luật về bảo vệ môi trường\n"
                         "• Hỗ trợ thông tin về quy định, thủ tục pháp lý\n"
                         "• Giải thích các quy định phức tạp một cách dễ hiểu\n"
                         "• Cung cấp nguồn tài liệu tham khảo chính xác"
            }
        }

    def _find_app_info_match(self, question: str) -> Optional[Dict]:
        """Find matching app information using GPT-based semantic similarity."""
        if not openai_client:
            return None
            
        try:
            # Create app questions list
            app_questions = []
            for info in self.app_info.values():
                app_questions.append(info["question"])
            
            # Create similarity checking prompt
            similarity_prompt = f"""
Câu hỏi người dùng: "{question}"

Danh sách câu hỏi về ứng dụng:
1. {app_questions[0]}
2. {app_questions[1]} 
3. {app_questions[2]}
4. {app_questions[3]}

Hãy đánh giá xem câu hỏi người dùng có ý nghĩa tương tự với câu hỏi nào trong danh sách không?

Trả lời chỉ một trong các giá trị sau:
- "0" nếu KHÔNG tương tự với bất kỳ câu hỏi nào
- "1" nếu tương tự với câu hỏi số 1
- "2" nếu tương tự với câu hỏi số 2
- "3" nếu tương tự với câu hỏi số 3
- "4" nếu tương tự với câu hỏi số 4

Chỉ trả lời MỘT SỐ duy nhất:"""

            response = openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": similarity_prompt}],
                max_tokens=10,
                temperature=0
            )
            
            result = response.choices[0].message.content.strip()
            app_keys = list(self.app_info.keys())
            
            if result in ["1", "2", "3", "4"]:
                index = int(result) - 1
                if index < len(app_keys):
                    return self.app_info[app_keys[index]]
            
            return None
                
        except Exception as e:
            logger.error(f"Error in app info similarity check: {e}")
            return None

    def handle_app_info_query(self, question: str) -> Optional[Dict]:
        """Handle app information queries."""
        app_match = self._find_app_info_match(question)
        if app_match:
            return {
                'answer': app_match['answer'],
                'sources': [],
                'query': question,
                'num_sources': 0,
                'is_app_info': True
            }
        return None

# Initialize systems - make sure FAQ system is initialized after openai_client
faq_system = None
app_info_system = AppInfoSystem()
pdf_catalog_system = PDFCatalogSystem()

def initialize_faq_system():
    """Initialize FAQ system after OpenAI client is ready."""
    global faq_system
    faq_system = FAQSystem()
    logger.info("FAQ system initialized")

def initialize_system():
    """Initialize the Weaviate connection and retriever system"""
    global retriever, query_engine, openai_client
    
    try:
        # Set up environment variables
        weaviate_url = os.environ.get("WEAVIATE_URL")
        weaviate_api_key = os.environ.get("WEAVIATE_API_KEY")
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        
        if not all([weaviate_url, weaviate_api_key, openai_api_key]):
            raise ValueError("Missing required environment variables")
        
        # Initialize OpenAI client for app info system
        openai_client = openai.OpenAI(api_key=openai_api_key)
        
        # Connect to Weaviate Cloud
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=weaviate_url,
            auth_credentials=Auth.api_key(weaviate_api_key),
            skip_init_checks=True,
        )
        
        logger.info("Weaviate client connected")
        
        # Set up the vector store (load existing index)
        class_name = "LlamaIndex_auto_EPR"
        vector_store_auto = WeaviateVectorStore(
            weaviate_client=client, 
            index_name=class_name
        )
        
        # Load the existing index from the vector store
        index = VectorStoreIndex.from_vector_store(vector_store_auto)
        
        # Try to use VectorIndexAutoRetriever first, fallback to regular VectorIndexRetriever
        try:
            # Set up vector store info for auto retriever
            vector_store_info = VectorStoreInfo(
                content_info="Quy định pháp luật về Bảo vệ Môi trường Việt Nam",
                metadata_info=[
                    MetadataInfo(
                        name="dieu",
                        description="Số điều trong văn bản pháp luật (ví dụ: '1', '2', '3')",
                        type="string",
                    ),
                    MetadataInfo(
                        name="dieu_title",
                        description="Tiêu đề/chủ đề của điều luật (ví dụ: 'Phạm vi điều chỉnh', 'Đối tượng áp dụng')",
                        type="string",
                    ),
                    MetadataInfo(
                        name="chuong",
                        description="Số chương bằng chữ số La Mã (ví dụ: 'I', 'II', 'III') trong văn bản pháp luật",
                        type="string",
                    ),
                    MetadataInfo(
                        name="chuong_title",
                        description="Tiêu đề của chương (ví dụ: 'NHỮNG QUY ĐỊNH CHUNG', 'BẢO VỆ MÔI TRƯỜNG')",
                        type="string",
                    ),
                    MetadataInfo(
                        name="muc",
                        description="Số mục (ví dụ: '1', '2', '3') trong chương, có thể để trống nếu không có mục",
                        type="string",
                    ),
                    MetadataInfo(
                        name="muc_title",
                        description="Tiêu đề của mục (ví dụ: 'BẢO VỆ MÔI TRƯỜNG NƯỚC'), có thể để trống nếu không có mục",
                        type="string",
                    ),
                    MetadataInfo(
                        name="pages",
                        description="Số trang xuất hiện quy định pháp luật này trong tài liệu gốc",
                        type="string",
                    ),
                ],
            )
            
            # Set up auto retriever with higher similarity_top_k for deduplication
            retriever = VectorIndexAutoRetriever(
                index,
                vector_store_info=vector_store_info,
                similarity_top_k=6,  # Get more results for deduplication
                empty_query_top_k=10,
                verbose=True,
            )
            logger.info("Using VectorIndexAutoRetriever")
            
        except Exception as auto_error:
            logger.warning(f"VectorIndexAutoRetriever failed, falling back to VectorIndexRetriever: {auto_error}")
            # Fallback to regular VectorIndexRetriever
            retriever = VectorIndexRetriever(
                index=index,
                similarity_top_k=6,  # Get more results for deduplication
            )
            logger.info("Using VectorIndexRetriever as fallback")
        
        # Set up query engine with Vietnamese response prompt
        llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
        
        # Create Vietnamese response template
        vietnamese_qa_prompt = PromptTemplate(
            """Bạn là một chuyên gia pháp lý về bảo vệ môi trường Việt Nam. Hãy trả lời câu hỏi bằng tiếng Việt dựa trên thông tin được cung cấp.

Ngữ cảnh pháp lý:
{context_str}

Câu hỏi: {query_str}

Hướng dẫn trả lời:
- Trả lời hoàn toàn bằng tiếng Việt
- Cung cấp thông tin chính xác và chi tiết
- Trích dẫn các điều luật cụ thể nếu có
- Giải thích một cách dễ hiểu

Trả lời:"""
        )
        
        query_engine = RetrieverQueryEngine.from_args(
            retriever, 
            llm=llm,
            text_qa_template=vietnamese_qa_prompt
        )
        
        # Initialize FAQ system now that OpenAI client is ready
        initialize_faq_system()
        
        logger.info("System initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error initializing system: {str(e)}")
        return False

@app.route('/')
def serve_frontend():
    """Serve the main HTML frontend"""
    return send_from_directory('static', 'index.html')

@app.route('/pdf_catalog.json')
def serve_pdf_catalog():
    """Serve PDF catalog JSON"""
    return send_from_directory('.', 'pdf_catalog.json')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'system_ready': retriever is not None and query_engine is not None
    })

@app.route('/query', methods=['POST'])
def process_query():
    """Process a legal query and return both answer and source nodes"""
    try:
        # Get query from request
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({'error': 'Missing query parameter'}), 400
        
        query_text = data['query'].strip()
        if not query_text:
            return jsonify({'error': 'Empty query'}), 400
        
        logger.info(f"Processing query: {query_text}")
        
        # PROCESSING ORDER AS REQUESTED:
        # 1. First check FAQ (frequently asked questions) - using GPT for intelligent matching
        faq_response = None
        if faq_system:  # Make sure FAQ system is initialized
            faq_response = faq_system.handle_faq_query(query_text)
        if faq_response:
            logger.info("Handled as FAQ query")
            return jsonify(faq_response)
        
        # 2. Then check PDF catalog (phụ lục parts)
        pdf_catalog_response = pdf_catalog_system.handle_pdf_catalog_query(query_text)
        if pdf_catalog_response:
            logger.info("Handled as PDF catalog query")
            return jsonify(pdf_catalog_response)
        
        # 3. Then check app information
        app_info_response = app_info_system.handle_app_info_query(query_text)
        if app_info_response:
            logger.info("Handled as app info query")
            return jsonify(app_info_response)
        
        # 4. Finally proceed with legal document search (VectorAutoRetriever pipeline)
        logger.info("Processing as legal document query")
        
        # Initialize fallback tracking
        used_fallback = False
        
        # Get response from query engine with error handling for filter issues
        try:
            response = query_engine.query(query_text)
            answer_text = str(response)
            used_fallback = False
        except Exception as query_error:
            if "Filter operator" in str(query_error) and "not supported" in str(query_error):
                logger.warning(f"Filter operator error encountered, switching to basic retriever: {query_error}")
                # Temporarily switch to a basic retriever if filter error occurs
                if hasattr(retriever, '_index'):
                    basic_retriever = VectorIndexRetriever(
                        index=retriever._index,
                        similarity_top_k=8  # Get more results for detailed answer
                    )
                    
                    # Create enhanced LLM with detailed prompting for fallback
                    enhanced_llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
                    
                    # Create a custom prompt for more detailed responses when using fallback
                    detailed_qa_prompt = PromptTemplate(
                        """Bạn là một chuyên gia pháp lý về bảo vệ môi trường Việt Nam. Hãy trả lời câu hỏi một cách chi tiết và toàn diện dựa trên thông tin được cung cấp.

Ngữ cảnh pháp lý:
{context_str}

Câu hỏi: {query_str}

Hướng dẫn trả lời:
1. Trả lời trực tiếp và cụ thể câu hỏi
2. Giải thích chi tiết các quy định liên quan
3. Nếu có nhiều khía cạnh, hãy trình bày từng phần một cách có hệ thống
4. Đưa ra ví dụ cụ thể nếu có thể
5. Nêu rõ các điều luật, khoản, điểm cụ thể được áp dụng
6. Kết thúc bằng tóm tắt ngắn gọn những điểm chính

Trả lời bằng tiếng Việt với ngôn ngữ pháp lý chính xác nhưng dễ hiểu:"""
                    )
                    
                    basic_query_engine = RetrieverQueryEngine.from_args(
                        basic_retriever, 
                        llm=enhanced_llm,
                        text_qa_template=detailed_qa_prompt
                    )
                    response = basic_query_engine.query(query_text)
                    answer_text = str(response)
                    used_fallback = True
                else:
                    raise query_error
            else:
                raise query_error
        
        # Get source nodes using retriever with error handling
        try:
            nodes = retriever.retrieve(QueryBundle(query_text))
        except Exception as retrieve_error:
            if "Filter operator" in str(retrieve_error) and "not supported" in str(retrieve_error):
                logger.warning(f"Filter operator error in retrieval, using basic retriever: {retrieve_error}")
                # Use basic retriever for source retrieval with more results
                if hasattr(retriever, '_index'):
                    basic_retriever = VectorIndexRetriever(
                        index=retriever._index,
                        similarity_top_k=8  # Get more sources for comprehensive answer
                    )
                    nodes = basic_retriever.retrieve(QueryBundle(query_text))
                    used_fallback = True
                else:
                    # If we can't access the index, return empty sources
                    nodes = []
            else:
                raise retrieve_error
        
        # Deduplicate source nodes (get more sources when using fallback)
        seen_articles = set()
        unique_sources = []
        max_sources = 5 if used_fallback else 3  # More sources for detailed fallback answers
        
        for node in nodes:
            # Create a unique identifier for each article
            metadata = node.node.metadata
            article_id = f"{metadata.get('dieu', '')}-{metadata.get('chuong', '')}-{metadata.get('muc', '')}"
            
            if article_id not in seen_articles and len(unique_sources) < max_sources:
                seen_articles.add(article_id)
                source_info = {
                    'metadata': metadata,
                    'text': node.node.text,
                    'score': node.score if hasattr(node, 'score') else None
                }
                unique_sources.append(source_info)
        
        logger.info(f"Found {len(unique_sources)} unique source nodes" + (" (using fallback mode)" if used_fallback else ""))
        
        # If legal document search found results, return them
        if unique_sources:
            # Add fallback indicator to response
            response_data = {
                'answer': answer_text,
                'sources': unique_sources,
                'query': query_text,
                'num_sources': len(unique_sources),
                'is_app_info': False,
                'is_pdf_catalog': False,
                'is_faq': False,
                'used_fallback': used_fallback
            }
            
            # Add additional metadata when using fallback mode
            if used_fallback:
                response_data['fallback_info'] = {
                    'reason': 'Enhanced retrieval mode for comprehensive answer',
                    'enhanced_features': ['More detailed explanations', 'Additional context', 'More source references']
                }
            
            return jsonify(response_data)
        
        # If nothing found, return a general response
        return jsonify({
            'answer': 'Xin lỗi, tôi không tìm thấy thông tin phù hợp với câu hỏi của bạn. Vui lòng thử diễn đạt lại câu hỏi hoặc liên hệ bộ phận hỗ trợ để được trợ giúp.',
            'sources': [],
            'query': query_text,
            'num_sources': 0,
            'is_app_info': False,
            'is_pdf_catalog': False,
            'is_faq': False,
            'used_fallback': False,
            'no_results_found': True
        })
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/search', methods=['POST'])
def search_documents():
    """Search for documents without generating an answer (just retrieval)"""
    try:
        # Get query from request
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({'error': 'Missing query parameter'}), 400
        
        query_text = data['query'].strip()
        if not query_text:
            return jsonify({'error': 'Empty query'}), 400
        
        # Get top_k from request (default to 3)
        top_k = data.get('top_k', 3)
        
        logger.info(f"Searching documents for: {query_text}")
        
        # Update retriever top_k temporarily
        original_top_k = retriever.similarity_top_k
        retriever.similarity_top_k = top_k * 2  # Get more for deduplication
        
        # Get source nodes with error handling
        try:
            nodes = retriever.retrieve(QueryBundle(query_text))
        except Exception as retrieve_error:
            if "Filter operator" in str(retrieve_error) and "not supported" in str(retrieve_error):
                logger.warning(f"Filter operator error in search, using basic retriever: {retrieve_error}")
                # Use basic retriever for search
                if hasattr(retriever, '_index'):
                    basic_retriever = VectorIndexRetriever(
                        index=retriever._index,
                        similarity_top_k=top_k * 2
                    )
                    nodes = basic_retriever.retrieve(QueryBundle(query_text))
                else:
                    # If we can't access the index, return empty results
                    nodes = []
            else:
                raise retrieve_error
        
        # Restore original top_k
        retriever.similarity_top_k = original_top_k
        
        # Deduplicate source nodes
        seen_articles = set()
        unique_sources = []
        
        for node in nodes:
            metadata = node.node.metadata
            article_id = f"{metadata.get('dieu', '')}-{metadata.get('chuong', '')}-{metadata.get('muc', '')}"
            
            if article_id not in seen_articles and len(unique_sources) < top_k:
                seen_articles.add(article_id)
                source_info = {
                    'metadata': metadata,
                    'text': node.node.text,
                    'score': node.score if hasattr(node, 'score') else None
                }
                unique_sources.append(source_info)
        
        logger.info(f"Found {len(unique_sources)} unique documents")
        
        return jsonify({
            'sources': unique_sources,
            'query': query_text,
            'num_sources': len(unique_sources)
        })
        
    except Exception as e:
        logger.error(f"Error searching documents: {str(e)}")
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# Initialize system when module loads (works with both Gunicorn and direct run)
if not initialize_system():
    logger.error("Failed to initialize system. Exiting.")
    exit(1)

if __name__ == '__main__':
    logger.info("Starting Flask application...")
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)