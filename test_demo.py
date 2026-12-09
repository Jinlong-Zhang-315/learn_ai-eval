import os
import json
import httpx

base_url = os.getenv(
    "LLM_BASE_URL",
    "http://localhost:8000/v1"
).rstrip("/")

headers = {}

if os.getenv("LLM_API_KEY"):
    headers["Authorization"] = (
        f"Bearer {os.environ['LLM_API_KEY']}"
    )

response = httpx.post(
    f"{base_url}/chat/completions",
    headers=headers,
    json={
        "model": os.environ["LLM_MODEL"],

        "messages": [
            {
                "role": "user",
                "content": (
                    "请调用get_order工具"
                    "查询订单O1001"
                )
            }
        ],

        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_order",
                    "description": "查询订单",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {
                                "type": "string"
                            }
                        },
                        "required": ["order_id"]
                    }
                }
            }
        ],

        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 512
    },
    timeout=60
)

print(response.status_code)

print(
    json.dumps(
        response.json(),
        ensure_ascii=False,
        indent=2
    )
)