#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from role_creator.llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_completion


def main() -> None:
    parser = argparse.ArgumentParser(description="Call an OpenAI-compatible Qwen chat completion endpoint.")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--system", default="你是一个严谨的中文文本处理助手。")
    parser.add_argument("--prompt", default="", help="User prompt. If empty, read from stdin.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--json", action="store_true", help="Print raw JSON response.")
    args = parser.parse_args()

    prompt = args.prompt if args.prompt else sys.stdin.read().strip()
    if not prompt:
        raise SystemExit("No prompt provided. Use --prompt or pipe text into stdin.")

    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    try:
        response = chat_completion(args.base_url, args.api_key, payload, args.timeout)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    print(response["choices"][0]["message"]["content"])

if __name__ == "__main__":
    main()
