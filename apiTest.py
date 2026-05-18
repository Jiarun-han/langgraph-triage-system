import requests
import json
import logging


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


url = "http://localhost:8012/v1/chat/completions"
headers = {"Content-Type": "application/json"}

# Set to True for streaming output, False for non-streaming
stream_flag = True

input_text = "Hello"
# input_text = "3*4"
# input_text = "Query health record for Zhang Sanjiu"
# input_text = "Query health record for Qian Qi"

data = {
    "messages": [{"role": "user", "content": input_text}],
    "stream": stream_flag,
    "userId": "8010",
    "conversationId": "8010"
}

# Streaming response handling
if stream_flag:
    full_response = ""
    try:
        with requests.post(url, stream=True, headers=headers, data=json.dumps(data)) as response:
            for line in response.iter_lines():
                if line:
                    json_str = line.decode('utf-8').removeprefix("data: ")
                    if not json_str:
                        logger.info("Received empty string, skipping...")
                        continue
                    if json_str.startswith('{') and json_str.endswith('}'):
                        try:
                            data = json.loads(json_str)
                            if 'delta' in data['choices'][0]:
                                delta_content = data['choices'][0]['delta'].get('content', '')
                                full_response += delta_content
                                logger.info(f"Streaming chunk: {delta_content}")
                            if data['choices'][0].get('finish_reason') == "stop":
                                logger.info("Stream ended")
                                logger.info(f"Full response: {full_response}")
                        except json.JSONDecodeError as e:
                            logger.info(f"JSON decode error: {e}")
                    else:
                        logger.info(f"Invalid JSON format: {json_str}")
    except Exception as e:
        logger.error(f"Error occurred: {e}")

# Non-streaming response handling
else:
    response = requests.post(url, headers=headers, data=json.dumps(data))
    content = response.json()['choices'][0]['message']['content']
    logger.info(f"Response content: {content}\n")
