#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


SYSTEM_PROMPT = "你是红楼梦角色行为预测模型。请根据上下文补全指定角色的行为，只输出原文风格的角色反应，不要解释。"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export mask behavior data to LLaMA-Factory alpaca format.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/hongloumeng_four_llm_local"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/llamafactory/hongloumeng_sft"))
    parser.add_argument("--system", default=SYSTEM_PROMPT)
    parser.add_argument("--include-type", default="", help="Comma-separated span types to include, e.g. behavior,dialogue,local. Empty means all.")
    args = parser.parse_args()

    include_types = {item.strip() for item in args.include_type.split(",") if item.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        src = args.input_dir / f"mask_behavior_{split}.jsonl"
        dst = args.out_dir / f"hongloumeng_sft_{split}.json"
        records = []
        with src.open(encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                if include_types and item["span_type"] not in include_types:
                    continue
                records.append(
                    {
                        "instruction": build_instruction(item),
                        "input": item["prompt"],
                        "output": item["target"],
                        "system": args.system,
                        "history": [],
                    }
                )
        dst.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{split}: {len(records)} -> {dst}")

    dataset_info = {
        "hongloumeng_sft_train": {
            "file_name": "hongloumeng_sft_train.json",
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
                "history": "history",
            },
        },
        "hongloumeng_sft_val": {
            "file_name": "hongloumeng_sft_val.json",
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
                "history": "history",
            },
        },
    }
    (args.out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")


def build_instruction(item: dict) -> str:
    span_type = item["span_type"]
    character = item["character"]
    if span_type == "local":
        return f"请补全【{character}】在 [MASK] 处的局部表情、动作或语气词。"
    if span_type == "dialogue":
        return f"请补全【{character}】在 [MASK] 处的台词反应。"
    return f"请补全【{character}】在 [MASK] 处的完整角色行为反应。"


if __name__ == "__main__":
    main()
