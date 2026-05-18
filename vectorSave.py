# Vectorize PDF files and persist them into ChromaDB
import os
import logging
from openai import OpenAI
import chromadb
import uuid
from utils import pdfSplitTest_Ch
from utils import pdfSplitTest_En

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# OpenAI configuration
OPENAI_API_BASE = os.getenv("OPENAI_BASE_URL")
OPENAI_EMBEDDING_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

# OneAPI configuration (e.g. Qwen via OneAPI)
ONEAPI_API_BASE = os.getenv("ONEAPI_BASE_URL", "http://localhost:3000/v1")
ONEAPI_EMBEDDING_API_KEY = os.getenv("ONEAPI_API_KEY")
ONEAPI_EMBEDDING_MODEL = "text-embedding-v1"

# Alibaba Qwen configuration
QWen_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWen_EMBEDDING_API_KEY = os.getenv("DASHSCOPE_API_KEY")
QWen_EMBEDDING_MODEL = "text-embedding-v1"

# Local open-source model via Ollama (e.g. bge-m3)
OLLAMA_API_BASE = "http://localhost:11434/v1"
OLLAMA_EMBEDDING_API_KEY = "ollama"
OLLAMA_EMBEDDING_MODEL = "bge-m3:latest"

# LLM provider: openai | qwen | oneapi | ollama
llmType = "qwen"

# Text language for PDF parsing: 'Chinese' or 'English'
TEXT_LANGUAGE = 'Chinese'
INPUT_PDF = "input/.pdf"
# TEXT_LANGUAGE = 'English'
# INPUT_PDF = "input/deepseek-v3-1-4.pdf"

# Page numbers to process; None means all pages
PAGE_NUMBERS = None
# PAGE_NUMBERS = [2, 3]

# ChromaDB storage path and collection name
CHROMADB_DIRECTORY = "chromaDB"
CHROMADB_COLLECTION_NAME = "demo001"

# Embedding config map keyed by provider
_EMBEDDING_CONFIGS = {
    'oneapi': (ONEAPI_API_BASE, ONEAPI_EMBEDDING_API_KEY, ONEAPI_EMBEDDING_MODEL),
    'qwen':   (QWen_API_BASE,   QWen_EMBEDDING_API_KEY,   QWen_EMBEDDING_MODEL),
    'ollama': (OLLAMA_API_BASE, OLLAMA_EMBEDDING_API_KEY, OLLAMA_EMBEDDING_MODEL),
    'openai': (OPENAI_API_BASE, OPENAI_EMBEDDING_API_KEY, OPENAI_EMBEDDING_MODEL),
}


def get_embeddings(texts):
    """Compute embeddings for a list of texts using the configured provider."""
    base_url, api_key, model = _EMBEDDING_CONFIGS.get(llmType, _EMBEDDING_CONFIGS['openai'])
    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        data = client.embeddings.create(input=texts, model=model).data
        return [x.embedding for x in data]
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        return []


def generate_vectors(data, max_batch_size=25):
    """Compute embeddings in batches to avoid API limits."""
    results = []
    for i in range(0, len(data), max_batch_size):
        batch = data[i:i + max_batch_size]
        results.extend(get_embeddings(batch))
    return results


class MyVectorDBConnector:
    """Wrapper around ChromaDB providing add and search operations."""

    def __init__(self, collection_name, embedding_fn):
        global CHROMADB_DIRECTORY
        chroma_client = chromadb.PersistentClient(path=CHROMADB_DIRECTORY)
        self.collection = chroma_client.get_or_create_collection(name=collection_name)
        self.embedding_fn = embedding_fn

    def add_documents(self, documents):
        """Add documents to the collection. Skips if data already exists."""
        if self.collection.count() > 0:
            logger.info("Collection already contains data. Skipping ingestion. Clear the collection first to re-ingest.")
            return
        self.collection.add(
            embeddings=self.embedding_fn(documents),
            documents=documents,
            ids=[str(uuid.uuid4()) for _ in range(len(documents))]
        )

    def search(self, query, top_n):
        """Search the vector store and return the top_n most similar results."""
        try:
            return self.collection.query(
                query_embeddings=self.embedding_fn([query]),
                n_results=top_n
            )
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            return []


def vectorStoreSave():
    """Parse PDF, vectorize text, and persist to ChromaDB."""
    global TEXT_LANGUAGE, CHROMADB_COLLECTION_NAME, INPUT_PDF, PAGE_NUMBERS

    if TEXT_LANGUAGE == 'Chinese':
        paragraphs = pdfSplitTest_Ch.getParagraphs(
            filename=INPUT_PDF,
            page_numbers=PAGE_NUMBERS,
            min_line_length=1
        )
        vector_db = MyVectorDBConnector(CHROMADB_COLLECTION_NAME, generate_vectors)
        vector_db.add_documents(paragraphs)
        search_results = vector_db.search("What is Zhang Sanjiu's basic information?", 5)
        logger.info(f"Search results: {search_results}")

    elif TEXT_LANGUAGE == 'English':
        paragraphs = pdfSplitTest_En.getParagraphs(
            filename=INPUT_PDF,
            page_numbers=PAGE_NUMBERS,
            min_line_length=1
        )
        vector_db = MyVectorDBConnector(CHROMADB_COLLECTION_NAME, generate_vectors)
        vector_db.add_documents(paragraphs)
        search_results = vector_db.search("How many parameters does DeepSeek V3 have?", 5)
        logger.info(f"Search results: {search_results}")


if __name__ == "__main__":
    vectorStoreSave()
