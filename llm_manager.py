from llama_index.core import Settings
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from config import Config

class LLMManager:
    """Manages LLM and embedding model initialization"""
    
    @staticmethod
    def initialize_models():
        """Initialize Gemini LLM with API key from config and local embeddings"""
        gemini_api_key = Config.get_gemini_api_key()
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file. Please add your Gemini API key to the .env file.")
            
        try:
            # Initialize Gemini LLM
            Settings.llm = Gemini(
                model="gemini-1.5-flash",
                api_key=gemini_api_key
            )
            
            # Initialize local embeddings
            Settings.embed_model = HuggingFaceEmbedding(
                model_name="BAAI/bge-small-en-v1.5"
            )
            
            return True, "✅ LLM and embeddings initialized successfully"
            
        except Exception as e:
            raise Exception(f"Failed to initialize LLM/Embeddings: {str(e)}")
    
    @staticmethod
    def get_model_info():
        """Get information about current models"""
        return {
            'llm_model': "gemini-1.5-flash",
            'embedding_model': "BAAI/bge-small-en-v1.5"
        }