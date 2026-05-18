import os
import logging
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Model provider configuration map
MODEL_CONFIGS = {
    "openai": {
        "base_url": os.getenv("OPENAI_BASE_URL"),
        "api_key": os.getenv("OPENAI_API_KEY"),
        "chat_model": "gpt-4o",
        "embedding_model": "text-embedding-3-small"
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.getenv("DASHSCOPE_API_KEY"),
        "chat_model": "qwen-max",
        "embedding_model": "text-embedding-v1"
    },
    "oneapi": {
        "base_url": os.getenv("ONEAPI_BASE_URL", "http://localhost:3000/v1"),
        "api_key": os.getenv("ONEAPI_API_KEY"),
        "chat_model": "qwen-max",
        "embedding_model": "text-embedding-v1"
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": os.getenv("OLLAMA_API_KEY", "ollama"),
        "chat_model": "qwen2.5:32b",
        "embedding_model": "bge-m3:latest"
    }
}

DEFAULT_LLM_TYPE = "qwen"
DEFAULT_TEMPERATURE = 0.5


class LLMInitializationError(Exception):
    """Raised when LLM initialization fails."""
    pass


def initialize_llm(llm_type: str = DEFAULT_LLM_TYPE) -> tuple[ChatOpenAI, OpenAIEmbeddings]:
    """Initialize chat and embedding LLM instances.

    Args:
        llm_type: Provider type. One of 'openai', 'oneapi', 'qwen', 'ollama'.

    Returns:
        Tuple of (ChatOpenAI, OpenAIEmbeddings).

    Raises:
        LLMInitializationError: If initialization fails.
    """
    try:
        if llm_type not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported LLM type: {llm_type}. Available: {list(MODEL_CONFIGS.keys())}")

        config = MODEL_CONFIGS[llm_type]

        # Ollama requires a placeholder API key
        if llm_type == "ollama":
            os.environ["OPENAI_API_KEY"] = "NA"

        llm_chat = ChatOpenAI(
            base_url=config["base_url"],
            api_key=config["api_key"],
            model=config["chat_model"],
            temperature=DEFAULT_TEMPERATURE,
            timeout=30,
            max_retries=2
        )

        llm_embedding = OpenAIEmbeddings(
            base_url=config["base_url"],
            api_key=config["api_key"],
            model=config["embedding_model"],
            deployment=config["embedding_model"]
        )

        logger.info(f"Successfully initialized {llm_type} LLM")
        return llm_chat, llm_embedding

    except ValueError as ve:
        logger.error(f"LLM config error: {str(ve)}")
        raise LLMInitializationError(f"LLM config error: {str(ve)}")
    except Exception as e:
        logger.error(f"Failed to initialize LLM: {str(e)}")
        raise LLMInitializationError(f"Failed to initialize LLM: {str(e)}")


def get_llm(llm_type: str = DEFAULT_LLM_TYPE) -> tuple[ChatOpenAI, OpenAIEmbeddings]:
    """Get LLM instances with fallback to default provider.

    Args:
        llm_type: Provider type.

    Returns:
        Tuple of (ChatOpenAI, OpenAIEmbeddings).
    """
    try:
        return initialize_llm(llm_type)
    except LLMInitializationError as e:
        logger.warning(f"Retrying with default config: {str(e)}")
        if llm_type != DEFAULT_LLM_TYPE:
            return initialize_llm(DEFAULT_LLM_TYPE)
        raise


if __name__ == "__main__":
    try:
        llm_openai = get_llm("openai")
        llm_qwen = get_llm("qwen")
        llm_invalid = get_llm("invalid_type")
    except LLMInitializationError as e:
        logger.error(f"Program terminated: {str(e)}")
