import gradio as gr
import requests
import json
import logging
import re
import uuid
import hashlib
import html
from datetime import datetime, timezone
from typing import NamedTuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger(__name__)

# Backend API URL
url = "http://localhost:8012/v1/chat/completions"
# Request headers
headers = {"Content-Type": "application/json"}

# Enable streaming output
stream_flag = True # False

# In-memory user database
users_db = {}
# Username -> user_id mapping
user_id_map = {}


def generate_unique_user_id(username):
    # Generate new UUID if username not yet mapped
    if username not in user_id_map:
        user_id = str(uuid.uuid4())
        # Ensure uniqueness
        while user_id in user_id_map.values():
            user_id = str(uuid.uuid4())
        # Store mapping
        user_id_map[username] = user_id
    # Return user ID
    return user_id_map[username]


def generate_unique_conversation_id(username):
    # Return username_uuid as conversation ID
    return f"{username}_{uuid.uuid4()}"

def format_response(full_text):
    """TODO: add docstring"""
    formatted_text = re.sub(r'<think>', '**Thinking**:\n', full_text)
    formatted_text = re.sub(r'</think>', '\n\n**Final Response**:\n', formatted_text)
    return formatted_text.strip()


def _hash_password(password: str) -> str:
    """Hash password with scrypt (salted, more secure than SHA-256)."""
    salt = hashlib.sha256(password.encode()).digest()[:16]  # Deterministic salt derived from password
    key = hashlib.scrypt(password.encode('utf-8'), salt=salt, n=16384, r=8, p=1)
    return salt.hex() + ":" + key.hex()


def _verify_password(password: str, stored: str) -> bool:
    """Verify password against stored scrypt hash."""
    try:
        salt_hex, key_hex = stored.split(":")
        salt = bytes.fromhex(salt_hex)
        key = hashlib.scrypt(password.encode('utf-8'), salt=salt, n=16384, r=8, p=1)
        return key.hex() == key_hex
    except Exception:
        return False


def _now_str() -> str:
    """Return current UTC time as a formatted string."""
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _stream_response(data, history):
    """Handle streaming SSE response, yielding updated chat history per chunk."""
    assistant_response = ""
    try:
        with requests.post(url, headers=headers, data=json.dumps(data), stream=True) as response:
            for line in response.iter_lines():
                if not line:
                    continue
                # Use removeprefix to avoid stripping valid characters
                raw = line.decode('utf-8')
                json_str = raw.removeprefix("data: ")
                if not json_str:
                    continue
                if json_str.startswith('{') and json_str.endswith('}'):
                    try:
                        response_data = json.loads(json_str)
                        if 'delta' in response_data['choices'][0]:
                            content = response_data['choices'][0]['delta'].get('content', '')
                            assistant_response += format_response(content)
                            updated_history = history[:-1] + [["assistant", assistant_response]]
                            yield updated_history, updated_history, None
                        if response_data.get('choices', [{}])[0].get('finish_reason') == "stop":
                            break
                    except json.JSONDecodeError as e:
                        logger.error(f"JSON decode error: {e}")
                        err_history = history[:-1] + [["assistant", "Error parsing response, please try again."]]
                        yield err_history, err_history, None
                        return
    except requests.RequestException as e:
        logger.error(f"Request failed: {e}")
        err_history = history[:-1] + [["assistant", "Request failed, please try again."]]
        yield err_history, err_history, None


def _non_stream_response(data, history):
    """Handle non-streaming response, return full reply."""
    response = requests.post(url, headers=headers, data=json.dumps(data))
    response_json = response.json()
    assistant_content = response_json['choices'][0]['message']['content']
    formatted_content = format_response(assistant_content)
    updated_history = history[:-1] + [["assistant", formatted_content]]
    yield updated_history, updated_history, None



def send_message(user_message, history, user_id, conversation_id, username):
    # XSS guard: escape user input before storing as title
    safe_message = html.escape(user_message)
    data = {
        "messages": [{"role": "user", "content": user_message}],
        "stream": stream_flag,
        "userId": user_id,
        "conversationId": conversation_id
    }

    history = history + [["user", html.escape(user_message)], ["assistant", "Generating response..."]]
    yield history, history, None

    if username and conversation_id:
        if not users_db[username]["conversations"][conversation_id].get("title_set", False):
            new_title = safe_message[:20] if len(safe_message) > 20 else safe_message
            users_db[username]["conversations"][conversation_id]["title"] = new_title
            users_db[username]["conversations"][conversation_id]["title_set"] = True

    if stream_flag:
        yield from _stream_response(data, history)
    else:
        yield from _non_stream_response(data, history)

# NamedTuple for login result (replaces multiple return values)
class LoginResult(NamedTuple):
    success: bool
    username: str | None
    user_id: str | None
    conversation_id: str | None
    message: str



def register(username, password):
    if username in users_db:
        return "Username already exists!"
    user_id = generate_unique_user_id(username)
    users_db[username] = {"password": _hash_password(password), "user_id": user_id, "conversations": {}}
    return "Registration successful! Close this dialog and log in."



def login(username, password):
    if username in users_db and _verify_password(password, users_db[username]["password"]):
        user_id = users_db[username]["user_id"]
        conversation_id = generate_unique_conversation_id(username)
        create_time = _now_str()
        users_db[username]["conversations"][conversation_id] = {
            "history": [], "title": "New Chat",
            "create_time": create_time, "title_set": False
        }
        return LoginResult(True, username, user_id, conversation_id, "Login successful!")
    return LoginResult(False, None, None, None, "Invalid username or password.")


def new_conversation(username):
    # User not logged in
    if username not in users_db:
        return "Please log in first.", None
    # Generate new conversation ID
    conversation_id = generate_unique_conversation_id(username)
    create_time = _now_str()
    users_db[username]["conversations"][conversation_id] = {
        "history": [],
        "title": "New Chat",
        "create_time": create_time,
        "title_set": False
    }
    return "New conversation created.", conversation_id


def get_conversation_list(username):
    # No user or no conversations
    if username not in users_db or not users_db[username]["conversations"]:
        return ["Select a conversation"]

    conv_list = []
    # Build conversation list
    for conv_id, details in users_db[username]["conversations"].items():

        title = details.get("title", "Untitled")
        # Get creation time
        create_time = details.get("create_time", _now_str())

        conv_list.append(f"{title} - {create_time}")
    # Prepend default option
    return ["Select a conversation"] + conv_list


def extract_conversation_id(selected_option, username):
    # Default option or unknown user
    if selected_option == "Select a conversation" or not username in users_db:
        return None
    # Build conversation list
    for conv_id, details in users_db[username]["conversations"].items():

        title = details.get("title", "Untitled")
        create_time = details.get("create_time", "")

        if f"{title} - {create_time}" == selected_option:
            return conv_id
    # No match found
    return None


def load_conversation(username, selected_option):
    # Default option or unknown user
    if selected_option == "Select a conversation" or not username in users_db:
        return []
    # Extract conversation ID from selected option
    conversation_id = extract_conversation_id(selected_option, username)
    # Return history if found
    if conversation_id in users_db[username]["conversations"]:
        return users_db[username]["conversations"][conversation_id]["history"]
    # Fallback to empty history
    return []

# Build Gradio frontend
with gr.Blocks(title="Chat Assistant", css="""
    .login-container { max-width: 400px; margin: 0 auto; padding-top: 100px; }
    .modal { position: fixed; top: 20%; left: 50%; transform: translateX(-50%); background: white; padding: 20px; max-width: 400px; box-shadow: 0 4px 8px rgba(0,0,0,0.2); border-radius: 8px; z-index: 1000; }
    .chat-area { padding: 20px; height: 80vh; }
    .header { display: flex; justify-content: space-between; align-items: center; padding: 10px; }
    .header-btn { margin-left: 10px; padding: 5px 10px; font-size: 14px; }
""") as demo:
    # State: login status
    logged_in = gr.State(False)
    # State: current username
    current_user = gr.State(None)
    # State: current user ID
    current_user_id = gr.State(None)
    # State: current conversation ID
    current_conversation = gr.State(None)
    # State: chat history
    chatbot_history = gr.State([])
    # State: conversation title
    conversation_title = gr.State("New Chat")

    # Login page (visible by default)
    with gr.Column(visible=True, elem_classes="login-container") as login_page:

        gr.Markdown("## Chat Assistant")

        login_username = gr.Textbox(label="", placeholder="Enter username")

        login_password = gr.Textbox(label="", placeholder="Enter password", type="password")

        with gr.Row():

            login_button = gr.Button("Login", variant="primary")

            register_button = gr.Button("Register", variant="secondary")

        login_output = gr.Textbox(label="Result", interactive=False)

    # Chat page (hidden until login)
    with gr.Column(visible=False) as chat_page:

        with gr.Row(elem_classes="header"):

            welcome_text = gr.Markdown("### Welcome,")

            with gr.Row():

                new_conv_button = gr.Button("New Chat", elem_classes="header-btn", variant="secondary")

                history_button = gr.Button("History", elem_classes="header-btn", variant="secondary")

                logout_button = gr.Button("Logout", elem_classes="header-btn", variant="secondary")


        with gr.Column(elem_classes="chat-area"):

            title_display = gr.Markdown("## Conversation Title", elem_id="title-display")

            chatbot = gr.Chatbot(label="Chat", height=450)

            with gr.Row():

                message = gr.Textbox(label="Message", placeholder="Type a message and press Enter", scale=8, container=False)

                send = gr.Button("Send", scale=2)

    # Register modal (hidden by default)
    with gr.Column(visible=False, elem_classes="modal") as register_modal:

        reg_username = gr.Textbox(label="", placeholder="Enter username")

        reg_password = gr.Textbox(label="", placeholder="Enter password", type="password")

        with gr.Row():

            reg_button = gr.Button("Submit", variant="primary")

            close_button = gr.Button("Close", variant="secondary")

        reg_output = gr.Textbox(label="Result", interactive=False)

    # History modal (hidden by default)
    with gr.Column(visible=False, elem_classes="modal") as history_modal:

        gr.Markdown("### Conversation History")

        conv_dropdown = gr.Dropdown(label="Select a conversation", choices=["Select a conversation"], value="Select a conversation")

        load_conv_button = gr.Button("Load", variant="primary")

        close_history_button = gr.Button("Close", variant="secondary")

    # Modal visibility helpers
    def show_register_modal(): return gr.update(visible=True)

    def hide_register_modal(): return gr.update(visible=False)

    def show_history_modal(username): return gr.update(visible=True), gr.update(choices=get_conversation_list(username), value="Select a conversation")

    def hide_history_modal(): return gr.update(visible=False)
    # Logout: reset all state
    def logout(): return False, None, None, gr.update(visible=True), gr.update(visible=False), "Logged out.", [], None, [], "New Chat"

    def update_welcome_text(username): return gr.update(value=f"### {username}")

    def update_title_display(title): return gr.update(value=f"## {title}")

    # Register button -> show modal
    register_button.click(show_register_modal, None, register_modal)
    # Close button -> hide modal
    close_button.click(hide_register_modal, None, register_modal)
    # Submit registration
    reg_button.click(register, [reg_username, reg_password], reg_output)

    # Login button event chain
    login_button.click(
        login, [login_username, login_password], [logged_in, current_user, current_user_id, current_conversation, login_output]
    ).then(
        # Toggle page visibility
        lambda logged: (gr.update(visible=not logged), gr.update(visible=logged)), [logged_in], [login_page, chat_page]
    ).then(
        # Update welcome text
        update_welcome_text, [current_user], welcome_text
    ).then(
        # Load current conversation history
        lambda username, conv_id: users_db[username]["conversations"][conv_id]["history"] if username and conv_id else [],
        [current_user, current_conversation], chatbot_history
    ).then(
        # Update conversation title
        lambda username, conv_id: users_db[username]["conversations"][conv_id].get("title", "New Chat") if username and conv_id else "New Chat",
        [current_user, current_conversation], conversation_title
    ).then(
        # Update title display
        update_title_display, [conversation_title], title_display)

    # Logout button
    logout_button.click(
        logout, None, [logged_in, current_user, current_user_id, login_page, chat_page, login_output, chatbot, current_conversation, chatbot_history, conversation_title]
    )

    # History button -> show modal
    history_button.click(show_history_modal, [current_user], [history_modal, conv_dropdown])
    # Close history modal
    close_history_button.click(hide_history_modal, None, history_modal)

    # New conversation button event chain
    new_conv_button.click(new_conversation, [current_user], [login_output, current_conversation]
    ).then(
        # Clear chatbot
        lambda: [], None, chatbot
    ).then(
        # Clear history state
        lambda: [], None, chatbot_history
    ).then(
        # Reset title
        lambda: "New Chat", None, conversation_title
    ).then(
        # Update title display
        update_title_display, [conversation_title], title_display)

    # Load conversation button event chain
    load_conv_button.click(load_conversation, [current_user, conv_dropdown], chatbot
    ).then(
        # Update current conversation ID
        lambda user, conv: extract_conversation_id(conv, user), [current_user, conv_dropdown], current_conversation
    ).then(
        # Update conversation title
        lambda username, conv: users_db[username]["conversations"][extract_conversation_id(conv, username)].get("title", "New Chat") if username and conv else "New Chat",
        [current_user, conv_dropdown], conversation_title
    ).then(
        # Update title display
        update_title_display, [conversation_title], title_display
    ).then(
        # Hide history modal
        hide_history_modal, None, history_modal)

    # Update chat history in users_db
    def update_history(chatbot_output, history, user, conv_id):
        # Persist history to users_db
        if user and conv_id: users_db[user]["conversations"][conv_id]["history"] = chatbot_output
        return chatbot_output

    # Send button event chain
    send.click(
        send_message, [message, chatbot_history, current_user_id, current_conversation, current_user], [chatbot, chatbot_history, conversation_title]
    ).then(
        # Update history
        update_history, [chatbot, chatbot_history, current_user, current_conversation], chatbot_history
    ).then(
        # Update conversation title
        lambda username, conv_id: users_db[username]["conversations"][conv_id].get("title", "New Chat") if username and conv_id else "New Chat",
        [current_user, current_conversation], conversation_title
    ).then(
        # Update title display
        update_title_display, [conversation_title], title_display
    ).then(
        # Clear input box
        lambda: "", None, message)

    # Enter key event chain
    message.submit(
        send_message, [message, chatbot_history, current_user_id, current_conversation, current_user], [chatbot, chatbot_history, conversation_title]
    ).then(
        # Update history
        update_history, [chatbot, chatbot_history, current_user, current_conversation], chatbot_history
    ).then(
        # Update conversation title
        lambda username, conv_id: users_db[username]["conversations"][conv_id].get("title", "New Chat") if username and conv_id else "New Chat",
        [current_user, current_conversation], conversation_title
    ).then(
        # Update title display
        update_title_display, [conversation_title], title_display
    ).then(
        # Clear input box
        lambda: "", None, message)


if __name__ == "__main__":
    # Launch Gradio on localhost:7860
    demo.launch(server_name="127.0.0.1", server_port=7860)