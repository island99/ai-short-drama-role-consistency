#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from export_sft import SYSTEM_PROMPT, build_instruction


GENERIC_REJECTED = [
    "你放心。",
    "你别哄我。",
    "你那里知道。",
    "这话很明白。",
    "你不用着急。",
    "这倒也罢了。",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export DPO preference data for LLaMA-Factory. "
            "Chosen responses are original targets; rejected responses are wrong-role or generic negatives."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/hongloumeng_four_llm_local"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/llamafactory/hongloumeng_dpo"))
    parser.add_argument("--system", default=SYSTEM_PROMPT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs-per-sample", type=int, default=2)
    parser.add_argument(
        "--include-generic-negatives",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add generic bland rejected answers such as '你放心。'.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        src = args.input_dir / f"mask_behavior_{split}.jsonl"
        records = build_preference_records(
            load_jsonl(src),
            rng=rng,
            system=args.system,
            max_pairs_per_sample=args.max_pairs_per_sample,
            include_generic_negatives=args.include_generic_negatives,
        )
        dst = args.out_dir / f"hongloumeng_dpo_{split}.json"
        dst.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{split}: {len(records)} -> {dst}")

    dataset_info = {
        "hongloumeng_dpo_train": dataset_entry("hongloumeng_dpo_train.json"),
        "hongloumeng_dpo_val": dataset_entry("hongloumeng_dpo_val.json"),
        "hongloumeng_dpo_test": dataset_entry("hongloumeng_dpo_test.json"),
    }
    (args.out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_preference_records(
    items: list[dict],
    *,
    rng: random.Random,
    system: str,
    max_pairs_per_sample: int,
    include_generic_negatives: bool,
) -> list[dict]:
    pools = build_negative_pools(items)
    records: list[dict] = []

    for item in items:
        rejected_candidates = pick_rejected(item, pools, rng, include_generic_negatives)
        for rejected in rejected_candidates[:max_pairs_per_sample]:
            if not valid_pair(item["target"], rejected):
                continue
            records.append(
                {
                    "instruction": build_instruction(item),
                    "input": item["prompt"],
                    "chosen": item["target"],
                    "rejected": rejected,
                    "system": system,
                    "history": [],
                    "meta": {
                        "id": item.get("id"),
                        "character": item.get("character"),
                        "span_type": item.get("span_type"),
                        "chapter_id": item.get("chapter_id"),
                    },
                }
            )

    rng.shuffle(records)
    return records


def build_negative_pools(items: list[dict]) -> dict[tuple[str, str], list[str]]:
    by_type_and_character: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in items:
        target = clean_text(item["target"])
        if target:
            by_type_and_character[(item["span_type"], item["character"])].append(target)
    return by_type_and_character


def pick_rejected(item: dict, pools: dict[tuple[str, str], list[str]], rng: random.Random, include_generic_negatives: bool) -> list[str]:
    span_type = item["span_type"]
    character = item["character"]
    negatives: list[str] = []

    other_roles = [key for key in pools if key[0] == span_type and key[1] != character]
    rng.shuffle(other_roles)
    for key in other_roles:
        candidates = [text for text in pools[key] if valid_pair(item["target"], text)]
        if candidates:
            negatives.append(rng.choice(candidates))
        if len(negatives) >= 2:
            break

    if include_generic_negatives:
        generic = GENERIC_REJECTED[:]
        rng.shuffle(generic)
        negatives.extend(generic[:2])

    return dedupe_preserve_order(negatives)


def valid_pair(chosen: str, rejected: str) -> bool:
    chosen = clean_text(chosen)
    rejected = clean_text(rejected)
    return bool(chosen and rejected and chosen != rejected and len(rejected) <= max(len(chosen) * 3, 80))


def clean_text(text: str) -> str:
    return " ".join((text or "").split())


def dedupe_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        normalized = clean_text(item)
        if normalized and normalized not in seen:
            seen.add(normalized)
            out.append(item)
    return out


def dataset_entry(file_name: str) -> dict:
    return {
        "file_name": file_name,
        "ranking": True,
        "formatting": "alpaca",
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "chosen": "chosen",
            "rejected": "rejected",
            "system": "system",
            "history": "history",
        },
    }


if __name__ == "__main__":
    main()
