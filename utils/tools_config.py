from langchain_chroma import Chroma
from langchain.tools.retriever import create_retriever_tool
from langchain_core.tools import tool
from utils.config import Config


def get_tools(llm_embedding):
    """Create and return the tool list.

    Args:
        llm_embedding: Embedding model instance for initializing the vector store.

    Returns:
        list: List of tools.
    """
    # Initialize Chroma vector store
    vectorstore = Chroma(
        persist_directory=Config.CHROMADB_DIRECTORY,
        collection_name=Config.CHROMADB_COLLECTION_NAME,
        embedding_function=llm_embedding,
    )
    retriever = vectorstore.as_retriever()

    # Health record retrieval tool
    retriever_tool = create_retriever_tool(
        retriever,
        name="retrieve",
        description="Health record query tool. Searches and returns health record information for a given user."
    )

    @tool
    def multiply(a: float, b: float) -> float:
        """Multiply two numbers and return the result."""
        return a * b

    return [retriever_tool, multiply]
