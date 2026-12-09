
import requests


class LLMClient:

    def __init__(self, base_url, model, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, prompt, temperature=0):
        response = requests.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": temperature,
                "max_tokens": 128
            },
            timeout=self.timeout
        )

        response.raise_for_status()

        data = response.json()

        return data["choices"][0]["message"]["content"]
