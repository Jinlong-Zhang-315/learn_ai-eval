
import requests
import time

BASE_URL = "http://localhost:8000/v1"
MODEL = "qwen3-vl-8b"

def run_case(name, overrides, expected_success):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "计算1+1"}
        ],
        "temperature": 0,
        "max_tokens": 128
    }

    payload.update(overrides)
    for key, value in overrides.items():
        if value is None:
            payload.pop(key, None)
    start = time.perf_counter()

    try:
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            json=payload,
            timeout=60
        )

        elapsed = time.perf_counter() - start

        if expected_success:
            passed = (
                response.status_code == 200
                and bool(response.json().get("choices"))
            )
        else:
            passed = 400 <= response.status_code < 500

        status = "PASS" if passed else "FAIL"

        print(
            f"[{status}] {name} "
            f"HTTP={response.status_code} "
            f"Time={elapsed:.2f}s"
        )

        if not passed:
            print(response.text[:500])

    except (requests.RequestException, ValueError) as e:
        print(f"[ERROR] {name}: {e}")


if __name__ == "__main__":
    run_case("正常请求", {}, True)

    run_case("非法模型", {
        "model": "nonexistent-model"
    }, False)

    run_case("非法temperature", {
        "temperature": -1
    }, False)

    run_case("temperature下边界", {
        "temperature": 0
    }, True)

    run_case("temperature上边界", {
        "temperature": 2
    }, True)

    run_case("temperature越界", {
        "temperature": 2.01
    }, False)

    run_case("messages类型错误", {
        "messages": 123
    }, False)

    run_case("messages缺失", {
            "messages": None
        }, False)

    run_case("max_tokens非法", {
                "max_tokens": -1
            }, False)

    