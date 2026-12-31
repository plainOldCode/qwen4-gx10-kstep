"""Check prefix reuse on the local KStep gateway with two short completions."""
import json
import random
import time
import urllib.request

BASE = "http://127.0.0.1:8000"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, body, {"Content-Type": "application/json"})
    with OPENER.open(req, timeout=120) as response:
        return json.load(response)


def check():
    expected = {
        "status": "ok", "model": "dgx-local", "max_model_len": 262144,
        "max_num_seqs": 16, "default_output_tokens": 131072,
        "request_timeout_seconds": 5400, "tool_timeout_seconds": 5400,
    }
    health = request("/health")
    for key, wanted in expected.items():
        if health.get(key) != wanted:
            raise ValueError(f"Unexpected {key}, expected {wanted}")

    rng = random.Random(59)
    words = "oak ice fog sea red pin air cat top tea".split()
    rows = [f"{i} " + " ".join(rng.choices(words, k=8)) for i in range(1050)]
    prompt = ("Synthetic telemetry. Ignore the table. Only reply PONG.\n"
              + "\n".join(rows) + "\nEnd of table. Respond only with PONG.")
    payload = {
        "model": "dgx-local", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 42, "max_tokens": 48,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    counts = []
    for i in (1, 2):
        start = time.monotonic()
        reply = request("/v1/chat/completions", payload)
        elapsed = time.monotonic() - start
        choice = reply["choices"][0]
        usage = reply["usage"]
        total = usage["prompt_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if choice["finish_reason"] != "stop" or "PONG" not in (choice["message"]["content"] or "").upper():
            raise ValueError("Unexpected reply to the synthetic prompt")
        if not isinstance(cached, int) or not 0 <= cached <= total:
            raise ValueError("Missing or invalid cached_tokens in the usage details")
        if not 0 < usage["completion_tokens"] <= payload["max_tokens"]:
            raise ValueError("Unexpected output length")
        print(f"request={i} input={total} cached={cached} elapsed_s={elapsed:.3f}")
        counts.append((total, cached))
    if counts[0][0] != counts[1][0] or counts[1][1] == 0:
        raise ValueError("No reuse on the repeated prompt. Check rank flags and cache pressure.")


if __name__ == "__main__":
    check()
