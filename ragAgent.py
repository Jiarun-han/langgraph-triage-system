# Logging module for runtime information
import logging
from concurrent_log_handler import ConcurrentRotatingFileHandler
# OS interface for file paths and environment variables
import os
# System module for operations like program exit
import sys
import threading
import time
# UUID module for generating unique identifiers
import uuid
# html.escape for sanitizing HTML special characters
from html import escape
# Type hint utilities
from typing import Literal, Annotated, Sequence, Optional
# TypedDict for typed dictionaries
from typing_extensions import TypedDict
# LangChain prompt template classes
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
# LangChain base message class
from langchain_core.messages import BaseMessage
# Message handler for appending messages
from langgraph.graph.message import add_messages
# Prebuilt tools condition and tool node
from langgraph.prebuilt import tools_condition, ToolNode
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_core.messages import ToolMessage
# StateGraph and START/END node definitions
from langgraph.graph import StateGraph, START, END
# Base storage interface
from langgraph.store.base import BaseStore
# Runnable configuration class
from langchain_core.runnables import RunnableConfig
# PostgreSQL store class
from langgraph.store.postgres import PostgresStore
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
# psycopg2 OperationalError for DB connection errors
from psycopg2 import OperationalError
# PostgreSQL checkpoint saver
from langgraph.checkpoint.postgres import PostgresSaver
# PostgreSQL connection pool
from psycopg_pool import ConnectionPool
# Pydantic base model and field utilities
from pydantic import BaseModel, Field
# Custom get_llm function
from utils.llms import get_llm
# Tool configuration module
from utils.tools_config import get_tools
# Centralized Config class
from utils.config import Config

# Configure logger (DEBUG or INFO)
logger = logging.getLogger(__name__)
# Set logger level to DEBUG
logger.setLevel(logging.DEBUG)
# logger.setLevel(logging.INFO)
logger.handlers = []  # Clear default handlers
# Use ConcurrentRotatingFileHandler
handler = ConcurrentRotatingFileHandler(
    # Log file path
    Config.LOG_FILE,

    maxBytes = Config.MAX_BYTES,
    # Keep up to 3 backup log files
    backupCount = Config.BACKUP_COUNT
)
# Set handler level to DEBUG
handler.setLevel(logging.DEBUG)
handler.setFormatter(logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
))
logger.addHandler(handler)


# Message state class using TypedDict
class MessagesState(TypedDict):
    # messages: sequence of BaseMessage, appended via add_messages
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # relevance_score: document relevance score ("yes" or "no")
    relevance_score: Annotated[Optional[str], "Relevance score of retrieved documents, 'yes' or 'no'"]
    # rewrite_count: number of query rewrites to prevent infinite loops
    rewrite_count: Annotated[int, "Number of times query has been rewritten"]

# Tool configuration manager
class ToolConfig:
    # Initialize with tool list and build routing config
    def __init__(self, tools):
        # Store tool list
        self.tools = tools
        # Build set of tool names
        self.tool_names = {tool.name for tool in tools}
        # Build routing config dynamically
        self.tool_routing_config = self._build_routing_config(tools)
        # Log initialization details
        logger.info(f"Initialized ToolConfig with tools: {self.tool_names}, routing: {self.tool_routing_config}")

    # Build routing config based on tool names
    def _build_routing_config(self, tools):
        # Map tool name -> target node
        routing_config = {}
        # Iterate over tools
        for tool in tools:
            # Normalize tool name to lowercase
            tool_name = tool.name.lower()
            # Route retrieval tools to grade_documents
            if "retrieve" in tool_name:
                # Retrieval tool -> grade_documents
                routing_config[tool_name] = "grade_documents"

                logger.debug(f"Tool '{tool_name}' routed to 'grade_documents' (retrieval tool)")

            else:
                # Non-retrieval tool -> generate
                routing_config[tool_name] = "generate"

                logger.debug(f"Tool '{tool_name}' routed to 'generate' (non-retrieval tool)")
        # Warn if no tools were processed
        if not routing_config:

            logger.warning("No tools provided or routing config is empty")
        # Return routing config
        return routing_config

    # Return tool list
    def get_tools(self):

        return self.tools

    # Return tool name set
    def get_tool_names(self):

        return self.tool_names

    # Return routing config
    def get_tool_routing_config(self):

        return self.tool_routing_config

# Document relevance score model
class DocumentRelevanceScore(BaseModel):

    binary_score: str = Field(description="Relevance score 'yes' or 'no'")


class ConnectionPoolError(Exception):
    """Raised when the database connection pool is not properly initialized or in an error state."""
    pass

# Extended ToolNode with parallel execution support
class ParallelToolNode(ToolNode):
    # Initialize with tool list and max worker threads
    def __init__(self, tools, max_workers: int = 5):
        # Call parent ToolNode initializer
        super().__init__(tools)
        # Max worker threads for the thread pool
        self.max_workers = max_workers  # 


    def _run_single_tool(self, tool_call: dict, tool_map: dict) -> ToolMessage:
        """TODO: add docstring"""

        try:
            # Extract tool name
            tool_name = tool_call["name"]
            # Look up tool instance
            tool = tool_map.get(tool_name)
            # Raise if tool not found
            if not tool:
                raise ValueError(f"Tool {tool_name} not found")
            # Execute tool
            result = tool.invoke(tool_call["args"])
            # Return result as ToolMessage
            return ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
                name=tool_name
            )

        except Exception as e:

            logger.error(f"Error executing tool {tool_call.get('name', 'unknown')}: {e}")

            return ToolMessage(
                content=f"Error: {str(e)}",
                tool_call_id=tool_call["id"],
                name=tool_call.get("name", "unknown")
            )


    def __call__(self, state: dict) -> dict:
        """TODO: add docstring"""

        logger.info("ParallelToolNode processing tool calls")
        # Get last message from state
        last_message = state["messages"][-1]
        # Get tool calls from last message
        tool_calls = getattr(last_message, "tool_calls", [])

        if not tool_calls:
            logger.warning("No tool calls found in state")
            return {"messages": []}

        # Build tool name -> instance map
        tool_map = {tool.name: tool for tool in self.tools}
        # Collect results
        results = []

        # Submit all tool calls to thread pool
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:

            future_to_tool = {
                executor.submit(self._run_single_tool, tool_call, tool_map): tool_call
                for tool_call in tool_calls
            }
            # Collect results as futures complete
            for future in as_completed(future_to_tool):

                try:

                    result = future.result()

                    results.append(result)

                except Exception as e:

                    logger.error(f"Tool execution failed: {e}")

                    tool_call = future_to_tool[future]

                    results.append(ToolMessage(
                        content=f"Unexpected error: {str(e)}",
                        tool_call_id=tool_call["id"],
                        name=tool_call.get("name", "unknown")
                    ))


        logger.info(f"Completed {len(results)} tool calls")

        return {"messages": results}


# Helper: safely retrieve the latest user question from state
def get_latest_question(state: MessagesState) -> Optional[str]:
    """

    Args:
        state: 

    Returns:
        Optional[str]:  None
    """
    try:
        # Validate messages list
        if not state.get("messages") or not isinstance(state["messages"], (list, tuple)) or len(state["messages"]) == 0:
            logger.warning("No valid messages found in state for getting latest question")
            return None

        # Walk backwards to find the most recent HumanMessage
        for message in reversed(state["messages"]):
            if message.__class__.__name__ == "HumanMessage" and hasattr(message, "content"):
                return message.content


        logger.info("No HumanMessage found in state")
        return None

    except Exception as e:
        logger.error(f"Error getting latest question: {e}")
        return None


# Filter messages for in-thread persistence (keep last 5 AI/Human messages)
def filter_messages(messages: list) -> list:
    """TODO: add docstring"""
    # Keep only AIMessage and HumanMessage
    filtered = [msg for msg in messages if msg.__class__.__name__ in ['AIMessage', 'HumanMessage']]
    # Return last 5 if more than 5
    return filtered[-5:] if len(filtered) > 5 else filtered


# Cross-thread memory store: save and retrieve user memories
def store_memory(question: BaseMessage, config: RunnableConfig, store: BaseStore) -> str:
    """

    Args:
        question: 
        config: 
        store: 

    Returns:
        str: 
    """
    namespace = ("memories", config["configurable"]["user_id"])
    try:
        # Search for relevant memories
        memories = store.search(namespace, query=str(question.content))
        user_info = "\n".join([d.value["data"] for d in memories])


        if "" in question.content.lower():
            memory = escape(question.content)
            store.put(namespace, str(uuid.uuid4()), {"data": memory})
            logger.info(f"Stored memory: {memory}")

        return user_info
    except Exception as e:
        logger.error(f"Error in store_memory: {e}")
        return ""


# Build an LLM processing chain with cached prompt template
def create_chain(llm_chat, template_file: str, structured_output=None):
    """ LLM 

    Args:
        llm_chat: 
        template_file: 
        structured_output: 

    Returns:
        Runnable: 

    Raises:
        FileNotFoundError: 
        ValueError: 
    """
    # Static cache and lock (initialized once)
    if not hasattr(create_chain, "prompt_cache"):
        # Prompt template cache
        create_chain.prompt_cache = {}
        # Thread lock for cache safety
        create_chain.lock = threading.Lock()

    # Path traversal guard: allowed dir based on __file__, not cwd
    allowed_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
    safe_path = os.path.abspath(template_file)
    if not safe_path.startswith(allowed_dir + os.sep) and safe_path != allowed_dir:
        logger.error(f": {template_file}")
        raise ValueError(f": {template_file}")

    try:
        # Check cache without lock first
        if template_file in create_chain.prompt_cache:
            prompt_template = create_chain.prompt_cache[template_file]
            logger.info(f"Using cached prompt template for {template_file}")
        else:
            # Acquire lock before writing to cache
            with create_chain.lock:
                # Double-check inside lock
                if template_file not in create_chain.prompt_cache:
                    logger.info(f"Loading and caching prompt template from {template_file}")

                    # Load using validated absolute path
                        create_chain.prompt_cache[template_file] = PromptTemplate.from_file(safe_path, encoding="utf-8")
                # Retrieve from cache
                prompt_template = create_chain.prompt_cache[template_file]

        # Build ChatPromptTemplate from template content
        prompt = ChatPromptTemplate.from_messages([("human", prompt_template.template)])
        # Return prompt | llm chain
        return prompt | (llm_chat.with_structured_output(structured_output) if structured_output else llm_chat)
    except FileNotFoundError:
        logger.error(f"Template file {template_file} not found")
        raise


# Retry up to 3 times with exponential backoff on OperationalError
@retry(stop=stop_after_attempt(3),wait=wait_exponential(multiplier=1, min=2, max=10),retry=retry_if_exception_type(OperationalError))
def test_connection(db_connection_pool: ConnectionPool) -> bool:
    """Test whether the connection pool is available."""
    with db_connection_pool.getconn() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1")
            result = cursor.fetchone()
            if result != (1,):
                raise ConnectionPoolError("")
    return True


# Periodically monitor connection pool usage and warn near capacity
def monitor_connection_pool(db_connection_pool: ConnectionPool, interval: int = 60):
    """Periodically monitor connection pool status."""
    def _monitor():
        while not db_connection_pool.closed:
            try:
                stats = db_connection_pool.get_stats()
                active = stats.get("connections_in_use", 0)
                total = db_connection_pool.max_size
                logger.info(f"Connection db_connection_pool status: {active}/{total} connections in use")
                if active >= total * 0.8:
                    logger.warning(f"Connection db_connection_pool nearing capacity: {active}/{total}")
            except Exception as e:
                logger.error(f"Failed to monitor connection db_connection_pool: {e}")
            time.sleep(interval)

    monitor_thread = threading.Thread(target=_monitor, daemon=True)
    monitor_thread.start()
    return monitor_thread



def agent(state: MessagesState, config: RunnableConfig, *, store: BaseStore, llm_with_tools, tool_config: ToolConfig) -> dict:
    """Agent node: decide whether to call tools or respond directly."""
    logger.info("Agent processing user query")
    try:
        question = state["messages"][-1]
        logger.info(f"agent question:{question}")
        user_info = store_memory(question, config, store)
        messages = filter_messages(state["messages"])
        # Use pre-bound llm_with_tools to avoid repeated bind_tools calls
        agent_chain = create_chain(llm_with_tools, Config.PROMPT_TEMPLATE_TXT_AGENT)
        response = agent_chain.invoke({"question": question, "messages": messages, "userInfo": user_info})
        return {"messages": [response]}
    except Exception as e:
        logger.error(f"Error in agent processing: {e}")
        return {"messages": [{"role": "system", "content": "Error processing request"}]}



def grade_documents(state: MessagesState, llm_chat) -> dict:
    """

    Args:
        state: 

    Returns:
        dict: 
    """
    logger.info("Grading documents for relevance")
    if not state.get("messages"):
        logger.error("Messages state is empty")
        return {
            "messages": [{"role": "system", "content": "State is empty, cannot grade"}],
            "relevance_score": None
        }

    try:
        # Get latest user question
        question = get_latest_question(state)
        # Last message holds tool output as context
        context = state["messages"][-1].content
        # logger.info(f"Evaluating relevance - Question: {question}, Context: {context}")

        # Build grading chain
        grade_chain = create_chain(llm_chat, Config.PROMPT_TEMPLATE_TXT_GRADE, DocumentRelevanceScore)
        # Invoke grading chain
        scored_result = grade_chain.invoke({"question": question, "context": context})

        # Extract score
        score = scored_result.binary_score
        logger.info(f"Document relevance score: {score}")


        return {
            # Keep messages unchanged
            "messages": state["messages"],
            # Store relevance score
            "relevance_score": score
        }
    except (IndexError, KeyError) as e:
        logger.error(f"Message access error: {e}")
        return {
            "messages": [{"role": "system", "content": "Unable to grade documents"}],
            "relevance_score": None
        }
    except Exception as e:
        logger.error(f"Unexpected error in grading: {e}")
        return {
            "messages": [{"role": "system", "content": "Error during grading"}],
            "relevance_score": None
        }



def rewrite(state: MessagesState, llm_chat) -> dict:
    """

    Args:
        state: 

    Returns:
        dict: 
    """

    logger.info("Rewriting query")

    try:
        # Get latest user question
        question = get_latest_question(state)
        # Build rewrite chain
        rewrite_chain = create_chain(llm_chat, Config.PROMPT_TEMPLATE_TXT_REWRITE)
        # Invoke rewrite chain
        response = rewrite_chain.invoke({"question": question})

        # Increment rewrite counter
        rewrite_count = state.get("rewrite_count", 0) + 1
        logger.info(f"Rewrite count: {rewrite_count}")

        return {"messages": [response], "rewrite_count": rewrite_count}

    except (IndexError, KeyError) as e:

        logger.error(f"Message access error in rewrite: {e}")

        return {"messages": [{"role": "system", "content": "Unable to rewrite query"}]}



def generate(state: MessagesState, llm_chat) -> dict:
    """

    Args:
        state: 

    Returns:
        dict: 
    """

    logger.info("Generating final response")

    try:
        # Get latest user question
        question = get_latest_question(state)
        # Last message holds tool output as context
        context = state["messages"][-1].content

        # Build generation chain
        generate_chain = create_chain(llm_chat, Config.PROMPT_TEMPLATE_TXT_GENERATE)
        # Invoke generation chain
        response = generate_chain.invoke({"context": context, "question": question})

        return {"messages": [response]}

    except (IndexError, KeyError) as e:

        logger.error(f"Message access error in generate: {e}")

        return {"messages": [{"role": "system", "content": "Unable to generate response"}]}



def route_after_tools(state: MessagesState, tool_config: ToolConfig) -> Literal["generate", "grade_documents"]:
    """
    

    Args:
        state: 
        tool_config: 

    Returns:
        Literal["generate", "grade_documents"]: 
    """
    # Validate messages list
    if not state.get("messages") or not isinstance(state["messages"], list):
        logger.error("Messages state is empty or invalid, defaulting to generate")
        return "generate"

    try:
        # Get last message to identify tool source
        last_message = state["messages"][-1]

        # No name attribute -> route to generate
        if not hasattr(last_message, "name") or last_message.name is None:
            logger.info("Last message has no name attribute, routing to generate")
            return "generate"

        # Unknown tool -> route to generate
        tool_name = last_message.name
        if tool_name not in tool_config.get_tool_names():
            logger.info(f"Unknown tool {tool_name}, routing to generate")
            return "generate"

        # Route based on config
        target = tool_config.get_tool_routing_config().get(tool_name, "generate")
        logger.info(f"Tool {tool_name} routed to {target} based on config")
        return target

    except IndexError:

        logger.error("No messages available in state, defaulting to generate")
        return "generate"
    except AttributeError:

        logger.error("Invalid message object, defaulting to generate")
        return "generate"
    except Exception as e:

        logger.error(f"Unexpected error in route_after_tools: {e}, defaulting to generate")
        return "generate"



def route_after_grade(state: MessagesState) -> Literal["generate", "rewrite"]:
    """
    

    Args:
        state:  messages  relevance_score 

    Returns:
        Literal["generate", "rewrite"]: 
    """
    # Validate state is a dict
    if not isinstance(state, dict):
        logger.error("State is not a valid dictionary, defaulting to rewrite")
        return "rewrite"

    # Validate messages field
    if "messages" not in state or not isinstance(state["messages"], (list, tuple)):
        logger.error("State missing valid messages field, defaulting to rewrite")
        return "rewrite"

    # Warn if messages empty
    if not state["messages"]:
        logger.warning("Messages list is empty, defaulting to rewrite")
        return "rewrite"

    # Get relevance score
    relevance_score = state.get("relevance_score")
    # Get rewrite count
    rewrite_count = state.get("rewrite_count", 0)
    logger.info(f"Routing based on relevance_score: {relevance_score}, rewrite_count: {rewrite_count}")

    # Force generate after 3 rewrites
    if rewrite_count >= 3:
        logger.info("Max rewrite limit reached, proceeding to generate")
        return "generate"

    try:
        # Validate score type
        if not isinstance(relevance_score, str):
            logger.warning(f"Invalid relevance_score type: {type(relevance_score)}, defaulting to rewrite")
            return "rewrite"

        # Relevant -> generate
        if relevance_score.lower() == "yes":
            logger.info("Documents are relevant, proceeding to generate")
            return "generate"

        # Not relevant -> rewrite
        logger.info("Documents are not relevant or scoring failed, proceeding to rewrite")
        return "rewrite"

    except AttributeError:

        logger.error("relevance_score is not a string or is None, defaulting to rewrite")
        return "rewrite"
    except Exception as e:

        logger.error(f"Unexpected error in route_after_grade: {e}, defaulting to rewrite")
        return "rewrite"


def _setup_persistence(db_pool: ConnectionPool, llm_embedding):
    """Initialize PostgresSaver (checkpointer) and PostgresStore."""
    try:
        checkpointer = PostgresSaver(db_pool)
        checkpointer.setup()
    except Exception as e:
        logger.error(f"Failed to setup PostgresSaver: {e}")
        raise ConnectionPoolError(f"Checkpointer setup failed: {str(e)}")
    try:
        store = PostgresStore(db_pool, index={"dims": 1536, "embed": llm_embedding})
        store.setup()
    except Exception as e:
        logger.error(f"Failed to setup PostgresStore: {e}")
        raise ConnectionPoolError(f"Store setup failed: {str(e)}")
    return checkpointer, store


def _validate_pool(db_connection_pool: ConnectionPool) -> None:
    """Validate connection pool; raise ConnectionPoolError if unavailable."""
    if db_connection_pool is None or db_connection_pool.closed:
        raise ConnectionPoolError("Connection pool not initialized or closed")
    try:
        active = db_connection_pool.get_stats().get("connections_in_use", 0)
        if active >= db_connection_pool.max_size:
            raise ConnectionPoolError("Connection pool exhausted")
        if not test_connection(db_connection_pool):
            raise ConnectionPoolError("Connection pool test failed")
        logger.info("Connection pool status: OK")
    except OperationalError as e:
        raise ConnectionPoolError(f"Connection pool test failed: {str(e)}")
    except ConnectionPoolError:
        raise
    except Exception as e:
        raise ConnectionPoolError(f"Unable to verify connection pool status: {str(e)}")



def save_graph_visualization(graph: StateGraph, filename: str = "graph.png") -> None:
    """

    Args:
        graph: 
        filename: 
    """

    try:
        # Write PNG in binary mode
        with open(filename, "wb") as f:
            # Render graph as Mermaid PNG
            f.write(graph.get_graph().draw_mermaid_png())

        logger.info(f"Graph visualization saved as {filename}")

    except IOError as e:

        logger.warning(f"Failed to save graph visualization: {e}")



def create_graph(db_connection_pool: ConnectionPool, llm_chat, llm_embedding, tool_config: ToolConfig) -> StateGraph:
    """TODO: add docstring"""
    _validate_pool(db_connection_pool)
    checkpointer, store = _setup_persistence(db_connection_pool, llm_embedding)

    # Pre-bind tools once to avoid repeated bind_tools per request
    llm_with_tools = llm_chat.bind_tools(tool_config.get_tools())

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", lambda state, config: agent(state, config, store=store, llm_with_tools=llm_with_tools, tool_config=tool_config))
    workflow.add_node("call_tools", ParallelToolNode(tool_config.get_tools(), max_workers=5))
    workflow.add_node("rewrite", lambda state: rewrite(state, llm_chat=llm_chat))
    workflow.add_node("generate", lambda state: generate(state, llm_chat=llm_chat))
    workflow.add_node("grade_documents", lambda state: grade_documents(state, llm_chat=llm_chat))

    workflow.add_edge(START, end_key="agent")
    workflow.add_conditional_edges(source="agent", path=tools_condition, path_map={"tools": "call_tools", END: END})
    workflow.add_conditional_edges(source="call_tools", path=lambda state: route_after_tools(state, tool_config), path_map={"generate": "generate", "grade_documents": "grade_documents"})
    workflow.add_conditional_edges(source="grade_documents", path=route_after_grade, path_map={"generate": "generate", "rewrite": "rewrite"})
    workflow.add_edge(start_key="generate", end_key=END)
    workflow.add_edge(start_key="rewrite", end_key="agent")

    return workflow.compile(checkpointer=checkpointer, store=store)


def graph_response(graph: StateGraph, user_input: str, config: dict, tool_config: ToolConfig) -> None:
    """

    Args:
        graph: 
        user_input: 
        config: 
    """
    try:
        # Stream graph events for user input
        events = graph.stream({"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0}, config)
        # Iterate events
        for event in events:
            # Iterate event values
            for value in event.values():
                # Skip invalid message payloads
                if "messages" not in value or not isinstance(value["messages"], list):
                    logger.warning("No valid messages in response")
                    continue

                # Get last message
                last_message = value["messages"][-1]

                # Handle tool call messages
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:

                    for tool_call in last_message.tool_calls:

                        if isinstance(tool_call, dict) and "name" in tool_call:

                            logger.info(f"Calling tool: {tool_call['name']}")

                    continue

                # Handle content messages
                if hasattr(last_message, "content"):
                    content = last_message.content

                    # Case 1: tool output
                    if hasattr(last_message, "name") and last_message.name in tool_config.get_tool_names():
                        tool_name = last_message.name
                        print(f"Tool Output [{tool_name}]: {content}")
                    # Case 2: LLM output
                    else:
                        print(f"Assistant: {content}")
                else:
                    # No content (intermediate state)
                    logger.info("Message has no content, skipping")
                    print("Assistant: no response received")
    except ValueError as ve:
        logger.error(f"Value error in response processing: {ve}")
        print("Assistant: value error while processing response")
    except Exception as e:
        logger.error(f"Error processing response: {e}")
        print("Assistant: unexpected error while processing response")


def _initialize_app():
    """LLM

    Returns:
        tuple: (graph, tool_config, db_connection_pool)
    """
    llm_chat, llm_embedding = get_llm(Config.LLM_TYPE)
    tools = get_tools(llm_embedding)
    tool_config = ToolConfig(tools)

    connection_kwargs = {"autocommit": True, "prepare_threshold": 0, "connect_timeout": 5}
    db_connection_pool = ConnectionPool(
        conninfo=Config.DB_URI, max_size=20, min_size=2,
        kwargs=connection_kwargs, timeout=10
    )
    try:
        db_connection_pool.open()
        logger.info("Database connection pool initialized")
    except Exception as e:
        logger.error(f"Failed to open connection pool: {e}")
        raise ConnectionPoolError(f"Failed to open connection pool: {str(e)}")

    monitor_connection_pool(db_connection_pool, interval=60)

    graph = create_graph(db_connection_pool, llm_chat, llm_embedding, tool_config)
    save_graph_visualization(graph)
    return graph, tool_config, db_connection_pool



def main():
    """Main function: initialize and run the chatbot."""
    db_connection_pool = None
    try:
        graph, tool_config, db_connection_pool = _initialize_app()

        print("Chatbot ready! Type 'quit', 'exit', or 'q' to exit.")
        config = {"configurable": {"thread_id": "1", "user_id": "1"}}
        while True:
            user_input = input("User: ").strip()
            if user_input.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break
            if not user_input:
                print("Please enter a message.")
                continue
            graph_response(graph, user_input, config, tool_config)

    except ConnectionPoolError as e:
        logger.error(f"Connection pool error: {e}")
        print(f"Error: connection pool issue - {e}")
        sys.exit(1)
    except RuntimeError as e:
        logger.error(f"Initialization error: {e}")
        print(f"Error: initialization failed - {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Goodbye!")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        print(f"Error: unexpected error - {e}")
        sys.exit(1)
    finally:
        if db_connection_pool and not db_connection_pool.closed:
            db_connection_pool.close()
            logger.info("Database connection pool closed")



if __name__ == "__main__":

    main()