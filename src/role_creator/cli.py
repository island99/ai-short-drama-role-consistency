from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import build_mask_samples, build_none_role_samples, build_role_samples, split_items, write_jsonl, write_stats
from .llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL
from .llm_refine import refine_spans_with_llm
from .spans import recall_spans
from .text import clean_text, discover_characters, split_chapters, split_paragraphs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mask behavior datasets from a Chinese novel txt file.")
    parser.add_argument("input", type=Path, help="Path to raw novel .txt")
    parser.add_argument("--out", type=Path, default=Path("data/processed"), help="Output directory")
    parser.add_argument("--characters", type=str, default="", help="Comma-separated character list. Auto-discovered if empty.")
    parser.add_argument(
        "--aliases",
        type=str,
        default="",
        help="Character aliases, e.g. '黛玉=林黛玉|林妹妹,宝玉=贾宝玉|宝二爷'. Canonical names are kept as labels.",
    )
    parser.add_argument("--max-characters", type=int, default=12)
    parser.add_argument("--max-prompt-chars", type=int, default=3000, help="Trim prompt around the mask marker.")
    parser.add_argument("--local-multiplier", type=int, default=1, help="Oversample local mask spans in final training data.")
    parser.add_argument("--none-ratio", type=float, default=0.25, help="Add none-class role samples at this ratio of positive role samples. 0 disables.")
    parser.add_argument("--use-llm-refine", action="store_true", help="Use Qwen to crop/filter candidate spans after rule recall.")
    parser.add_argument("--llm-refine-limit", type=int, default=0, help="Only refine the first N spans. 0 means all spans.")
    parser.add_argument("--llm-base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--llm-model", default=DEFAULT_MODEL)
    parser.add_argument("--llm-api-key", default="EMPTY")
    parser.add_argument("--llm-timeout", type=float, default=120)
    parser.add_argument("--llm-context-chars", type=int, default=1600, help="Max source context chars sent to LLM refine.")
    parser.add_argument("--llm-max-output-chars", type=int, default=240, help="Drop LLM-refined spans longer than this. 0 disables.")
    parser.add_argument("--llm-progress-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = args.input.read_text(encoding="utf-8")
    text = clean_text(raw)
    paragraphs = split_paragraphs(split_chapters(text))
    characters = (
        [item.strip() for item in args.characters.split(",") if item.strip()]
        if args.characters
        else discover_characters(paragraphs, limit=args.max_characters)
    )
    aliases = _parse_aliases(args.aliases, characters)
    spans = recall_spans(paragraphs, characters, aliases=aliases)
    rejected_spans = []
    if args.use_llm_refine:
        spans = refine_spans_with_llm(
            paragraphs,
            spans,
            base_url=args.llm_base_url,
            model=args.llm_model,
            api_key=args.llm_api_key,
            timeout=args.llm_timeout,
            limit=args.llm_refine_limit,
            max_context_chars=args.llm_context_chars,
            max_output_chars=args.llm_max_output_chars,
            progress_every=args.llm_progress_every,
            rejected_out=rejected_spans,
        )
    mask_samples = build_mask_samples(
        paragraphs,
        spans,
        max_prompt_chars=args.max_prompt_chars,
        local_multiplier=args.local_multiplier,
        seed=args.seed,
    )
    role_samples = build_role_samples(mask_samples)
    if args.none_ratio > 0:
        role_samples.extend(
            build_none_role_samples(
                paragraphs,
                aliases=aliases,
                count=int(len(role_samples) * args.none_ratio),
                seed=args.seed,
                rejected_spans=rejected_spans,
            )
        )

    args.out.mkdir(parents=True, exist_ok=True)
    write_stats(args.out / "stats.json", spans, characters)

    for split, items in split_items(mask_samples, seed=args.seed).items():
        write_jsonl(args.out / f"mask_behavior_{split}.jsonl", items)
    for split, items in split_items(role_samples, seed=args.seed).items():
        write_jsonl(args.out / f"role_classifier_{split}.jsonl", items)

    print(f"characters={len(characters)} spans={len(spans)} mask_samples={len(mask_samples)} out={args.out}")


def _parse_aliases(raw: str, characters: list[str]) -> dict[str, str]:
    aliases = {name: name for name in characters}
    if not raw:
        return aliases
    for group in raw.split(","):
        group = group.strip()
        if not group:
            continue
        if "=" not in group:
            aliases[group] = group
            continue
        canonical, alias_text = group.split("=", 1)
        canonical = canonical.strip()
        if not canonical:
            continue
        aliases[canonical] = canonical
        for alias in alias_text.split("|"):
            alias = alias.strip()
            if alias:
                aliases[alias] = canonical
    return aliases


if __name__ == "__main__":
    main()
