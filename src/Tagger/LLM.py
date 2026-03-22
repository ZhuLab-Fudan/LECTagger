import json
import requests


class GPTClient:
    def __init__(self, api_key, base_url="", system_prompt=""):
        self.api_key = api_key
        self.base_url = base_url
        self.system_prompt = system_prompt
        self.messages = []
        if self.system_prompt: self.messages.append({"role": "system", "content": self.system_prompt})

    def chat_completions_create(self, model, messages, temperature=0.0):
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", 'Content-Type': 'application/json'}
        payload = {
            "model": model,
            "messages": self.messages + messages,
            "stream": False,
            "temperature": temperature
        }
        try:
            response = requests.post(url=url, headers=headers, data=json.dumps(payload))
            if response.status_code == 200:
                return response.json()
            else:
                print("Error:", response.status_code, response)
        except requests.exceptions.ConnectionError:
            raise ConnectionError(f"Failed to connect to {self.base_url}. ")
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Request to {self.base_url} timed out. ")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                raise ValueError(f"Error: {str(e)}")
            else:
                raise
