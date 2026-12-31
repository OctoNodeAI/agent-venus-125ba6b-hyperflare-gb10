#!/usr/bin/env python3
"""Verify Agent-Venus-125BA6B HyperFlare /v1/models (256K), medium thinking, no-think toggle, and code."""

import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def stream_chat(base_url, headers, body):
    request = Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={**headers, "Content-Type": "application/json"},
    )
    content = []
    reasoning = []
    finish_reason = None
    usage = None
    done = False
    with urlopen(request, timeout=180) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("Expected a text/event-stream response")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            frame = json.loads(payload)
            if "error" in frame:
                raise ValueError(f"Server returned a stream error: {frame['error']}")
            if frame.get("usage"):
                usage = frame["usage"]
            for choice in frame.get("choices", []):
                delta = choice.get("delta", {})
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                finish_reason = choice.get("finish_reason") or finish_reason
    return "".join(content).strip(), "".join(reasoning).strip(), finish_reason, done, usage


def smoke(base_url, model):
    headers = {}
    key_file = os.environ.get("FLARE_API_KEY_FILE")
    if key_file:
        headers["Authorization"] = "Bearer " + Path(key_file).read_text().strip()

    with urlopen(Request(base_url + "/v1/models", headers=headers), timeout=10) as response:
        models = json.load(response)["data"]
    served = next((entry for entry in models if entry["id"] == model), None)
    if served is None:
        raise ValueError(f"Expected model {model}, available: {[entry['id'] for entry in models]}")
    print("MODEL:", json.dumps(served, ensure_ascii=False), flush=True)

    # 1. Medium reasoning effort check (Agent-Venus-125BA6B supports low / medium / xhigh, NOT high)
    body1 = {
        "model": model,
        "messages": [{"role": "user", "content": "只输出最终数字：17 加 25 等于多少？"}],
        "reasoning_effort": "medium",
        "temperature": 0,
        "max_tokens": 512,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ans1, reas1, fin1, done1, usage1 = stream_chat(base_url, headers, body1)
    if not done1 or fin1 != "stop" or "42" not in ans1:
        raise ValueError(f"Unexpected SSE result (medium): ans={ans1!r}, fin={fin1}, done={done1}")
    print(
        f"CHECK 1 (reasoning_effort=medium): PASS | answer={ans1!r} | reasoning_len={len(reas1)} | usage={usage1}",
        flush=True,
    )

    # 2. enable_thinking=false check
    body2 = {
        "model": model,
        "messages": [{"role": "user", "content": "只输出最终数字：19 加 23 等于多少？"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ans2, reas2, fin2, done2, usage2 = stream_chat(base_url, headers, body2)
    if not done2 or fin2 != "stop" or "42" not in ans2:
        raise ValueError(f"Unexpected SSE result (no-think): ans={ans2!r}, fin={fin2}, done={done2}")
    print(
        f"CHECK 2 (enable_thinking=false): PASS | answer={ans2!r} | reasoning_len={len(reas2)} | usage={usage2}",
        flush=True,
    )

    # 3. Short Python function sanity check
    body3 = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "用 Python 写一个两数之和函数 add(a, b)，只返回代码块，不要多余解释。",
            }
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ans3, reas3, fin3, done3, usage3 = stream_chat(base_url, headers, body3)
    if not done3 or "def add" not in ans3 or "return" not in ans3:
        raise ValueError(f"Unexpected code result: ans={ans3!r}, fin={fin3}, done={done3}")
    print(f"CHECK 3 (python code): PASS | answer={ans3!r}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: smoke.py BASE_URL MODEL")
    try:
        smoke(*sys.argv[1:])
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
