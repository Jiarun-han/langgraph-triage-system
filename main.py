# OS interface for file paths and environment variables
import os
# Regular expression utilities
import re
# JSON serialization/deserialization
import json
# Async context manager support
from contextlib import asynccontextmanager
# Type hints
from typing import List, Tuple
# FastAPI web framework
from fastapi import FastAPI, HTTPException, Depends
# JSON and streaming response types
from fastapi.responses import JSONResponse, StreamingResponse
# ASGI server
import uvicorn
# Logging
import logging
from concurrent_log_handler import ConcurrentRotatingFileHandler
# System utilities
import sys
import time
# UUID generation
import uuid
# Type hints
from typing import Optional
# Pydantic models
from pydantic import BaseModel, Field
# Import from ragAgent
from ragAgent import (
    ToolConfig,
    create_graph,
    save_graph_visualization,
    get_llm,
    get_tools,
    Config,
    ConnectionPool,
    ConnectionPoolError,
    monitor_connection_pool,
)


# LangSmith tracing (optional)
# os.environ["LANGCHAIN_TRACING_V2"] = "true"
# os.environ["LANGCHAIN_API_KEY"] = "<your_langsmith_api_key>"


# Configure logger
logger = logging.getLogger(__name__)
# Set logger level to DEBUG
logger.setLevel(logging.DEBUG)
# logger.setLevel(logging.INFO)
logger.handlers = []  # Clear default handlers
# Use ConcurrentRotatingFileHandler
handler = ConcurrentRotatingFileHandler(
    # Log file
    Config.LOG_FILE,

    maxBytes = Config.MAX_BYTES,
    # Keep 3 backup files
    backupCount = Config.BACKUP_COUNT
)
# Set handler level to DEBUG
handler.setLevel(logging.DEBUG)
handler.setFormatter(logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
))
logger.addHandler(handler)


# Pydantic models for API request/response

class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    messages: List[Message]
    stream: Optional[bool] = False
    userId: Optional[str] = None
    conversationId: Optional[str] = None


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    choices: List[ChatCompletionResponseChoice]
    system_fingerprint: Optional[str] = None


def format_response(response):
    """

    Args:
        response: 

    Returns:
        
    """
    # Split into paragraphs on 2+ consecutive newlines
    paragraphs = re.split(r'\n{2,}', response)
    # Collect formatted paragraphs
    formatted_paragraphs = []
    # Process each paragraph
    for para in paragraphs:
        # Handle code blocks
        if '```' in para:

            parts = para.split('```')
            for i, part in enumerate(parts):
                # Odd indices are code blocks
                if i % 2 == 1:  # code block

                    parts[i] = f"\n```\n{part.strip()}\n```\n"

            para = ''.join(parts)
        else:
            # Add line break after sentence-ending periods
            para = para.replace('. ', '.\n')


        formatted_paragraphs.append(para.strip())
    # Join paragraphs with double newline
    return '\n\n'.join(formatted_paragraphs)


# FastAPI lifespan: initialize on startup, clean up on shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
     FastAPI 

    Args:
        app (FastAPI): FastAPI 

    Yields:
        None:  yield yield 

    Raises:
        ConnectionPoolError: 
        Exception: 
    """
    # Initialize connection pool reference
    db_connection_pool = None
    try:
        llm_chat, llm_embedding = get_llm(Config.LLM_TYPE)
        tools = get_tools(llm_embedding)
        app.state.tool_config = ToolConfig(tools)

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

        try:
            app.state.graph = create_graph(db_connection_pool, llm_chat, llm_embedding, app.state.tool_config)
        except ConnectionPoolError as e:
            logger.error(f"Graph creation failed: {e}")
            sys.exit(1)

        save_graph_visualization(app.state.graph)

    except ConnectionPoolError as e:
        logger.error(f"Connection pool error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)

    yield
    if db_connection_pool and not db_connection_pool.closed:
        db_connection_pool.close()
        logger.info("Database connection pool closed")
    logger.info("The service has been shut down")

# Create FastAPI app with lifespan handler
app = FastAPI(lifespan=lifespan)


# Handle non-streaming response: collect full output and return JSON
async def handle_non_stream_response(user_input, graph, tool_config, config):
    """
    

    Args:
        user_input (str): 
        graph: 
        tool_config: 
        config (dict): 

    Returns:
        JSONResponse:  JSON 
    """

    content = None
    try:
        # Stream graph events
        events = graph.stream({"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0}, config)

        for event in events:

            for value in event.values():
                # Skip invalid payloads
                if "messages" not in value or not isinstance(value["messages"], list):

                    logger.warning("No valid messages in response")
                    continue

                # Get last message
                last_message = value["messages"][-1]

                # Skip tool call messages
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:

                    for tool_call in last_message.tool_calls:

                        if isinstance(tool_call, dict) and "name" in tool_call:

                            logger.info(f"Calling tool: {tool_call['name']}")

                    continue

                # Extract content
                if hasattr(last_message, "content"):

                    content = last_message.content

                    # Tool output
                    if hasattr(last_message, "name") and last_message.name in tool_config.get_tool_names():

                        tool_name = last_message.name

                        logger.info(f"Tool Output [{tool_name}]: {content}")
                    # LLM output
                    else:

                        logger.info(f"Final Response is: {content}")
                else:

                    logger.info("Message has no content, skipping")
    except ValueError as ve:

        logger.error(f"Value error in response processing: {ve}")
    except Exception as e:

        logger.error(f"Error processing response: {e}")

    # Format response or return default
    formatted_response = str(format_response(content)) if content else "No response generated"

    logger.info(f"Results for Formatting: {formatted_response}")

    # Build response object
    try:
        response = ChatCompletionResponse(
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content=formatted_response),
                    finish_reason="stop"
                )
            ]
        )
    except Exception as resp_error:

        logger.error(f"Error creating response object: {resp_error}")

        response = ChatCompletionResponse(
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content="Error generating response"),
                    finish_reason="error"
                )
            ]
        )


    logger.info(f"Send response content: \n{response}")
    # Return JSON response
    return JSONResponse(content=response.model_dump())


# Handle streaming response via SSE
async def handle_stream_response(user_input, graph, config):
    """
    

    Args:
        user_input (str): 
        graph: 
        config (dict): 

    Returns:
        StreamingResponse:  text/event-stream
    """
    async def generate_stream():
        """
        

        Yields:
            str:  SSE (Server-Sent Events)

        Raises:
            Exception: 
        """
        try:
            # Generate unique chunk ID
            chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
            # Stream graph in message mode
            stream_data = graph.stream(
                {"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0},
                config,
                stream_mode="messages"
            )

            for message_chunk, metadata in stream_data:
                try:
                    # Get current node name
                    node_name = metadata.get("langgraph_node") if metadata else None
                    # Only stream from generate and agent nodes
                    if node_name in ["generate", "agent"]:

                        chunk = getattr(message_chunk, 'content', '')

                        logger.info(f"Streaming chunk from {node_name}: {chunk}")

                        yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'choices': [{'index': 0, 'delta': {'content': chunk}, 'finish_reason': None}]})}\n\n"
                except Exception as chunk_error:

                    logger.error(f"Error processing stream chunk: {chunk_error}")
                    continue

            # Send stream end marker
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        except Exception as stream_error:

            logger.error(f"Stream generation error: {stream_error}")

            yield f"data: {json.dumps({'error': 'Stream processing failed'})}\n\n"

    # Return StreamingResponse
    return StreamingResponse(generate_stream(), media_type="text/event-stream")


# Dependency: retrieve graph and tool_config from app.state
async def get_dependencies() -> Tuple[any, any]:
    if not hasattr(app.state, "graph") or not hasattr(app.state, "tool_config"):
        raise HTTPException(status_code=500, detail="Service not initialized")
    return app.state.graph, app.state.tool_config


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, dependencies: Tuple[any, any] = Depends(get_dependencies)):
    """TODO: add docstring"""
    try:
        graph, tool_config = dependencies
        if not request.messages or not request.messages[-1].content:
            logger.error("Invalid request: empty or invalid messages")
            raise HTTPException(status_code=400, detail="Messages cannot be empty or invalid")
        user_input = request.messages[-1].content
        # Log injection guard: strip newlines
        sanitized_input = user_input.replace('\n', '\\n').replace('\r', '\\r')
        logger.info(f"The user's user_input is: {sanitized_input}")

        config = {
            "configurable": {
                "thread_id": f"{getattr(request, 'userId', 'unknown')}@@{getattr(request, 'conversationId', 'default')}",
                "user_id": getattr(request, 'userId', 'unknown')
            }
        }

        if request.stream:
            return await handle_stream_response(user_input, graph, config)
        return await handle_non_stream_response(user_input, graph, tool_config, config)

    except Exception as e:
        logger.error(f"Error handling chat completion: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    logger.info(f"Starting server on port {Config.PORT}")
    # Start uvicorn ASGI server

    uvicorn.run(app, host=Config.HOST, port=Config.PORT)


