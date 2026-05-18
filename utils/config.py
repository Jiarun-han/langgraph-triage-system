# config.py
import os

# Project root directory (L1-Project-2/), computed from this file's location to avoid cwd dependency
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Config:
    """Centralized configuration class managing all constants."""

    # Prompt template file paths (absolute, independent of cwd)
    PROMPT_TEMPLATE_TXT_AGENT = os.path.join(_BASE_DIR, "prompts", "prompt_template_agent.txt")
    PROMPT_TEMPLATE_TXT_GRADE = os.path.join(_BASE_DIR, "prompts", "prompt_template_grade.txt")
    PROMPT_TEMPLATE_TXT_REWRITE = os.path.join(_BASE_DIR, "prompts", "prompt_template_rewrite.txt")
    PROMPT_TEMPLATE_TXT_GENERATE = os.path.join(_BASE_DIR, "prompts", "prompt_template_generate.txt")

    # ChromaDB configuration
    CHROMADB_DIRECTORY = os.path.join(_BASE_DIR, "chromaDB")
    CHROMADB_COLLECTION_NAME = "demo001"

    # Log file configuration
    LOG_FILE = os.path.join(_BASE_DIR, "output", "app.log")
    MAX_BYTES = 5 * 1024 * 1024
    BACKUP_COUNT = 3

    # PostgreSQL database URI
    DB_URI = os.getenv("DB_URI", "postgresql://kevin:123456@localhost:5432/postgres?sslmode=disable")

    # LLM provider: openai | qwen | oneapi | ollama
    LLM_TYPE = "qwen"

    # API server host and port
    HOST = "0.0.0.0"
    PORT = 8012
