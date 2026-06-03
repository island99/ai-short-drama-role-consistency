from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional, TypeVar

from .models import CandidateSpan, MaskSample, Paragraph, RoleSample

T = TypeVar("T")


def build_mask_samples(
    paragraphs: list[Paragraph],
    spans: list[CandidateSpan],
    before: int = 5,
    after: int = 1,
    max_prompt_chars: int = 3000,
    local_multiplier: int = 1,
    seed: int = 42,
) -> list[MaskSample]:
    rng = random.Random(seed)
    by_chapter = _paragraph_index(paragraphs)
    samples: list[MaskSample] = []

    for idx, span in enumerate(_mix_span_types(spans, rng, local_multiplier=local_multiplier)):
        chapter = by_chapter[span.chapter_id]
        prompt = _mask_prompt(chapter, span, before=before, after=after)
        prompt = _trim_around_mask(prompt, max_prompt_chars)
        samples.append(
            MaskSample(
                id=f"mask-{idx:08d}",
                character=span.character,
                span_type=span.span_type,
                prompt=prompt,
                target=span.text,
                chapter_id=span.chapter_id,
                source={
                    "start_paragraph_id": span.start_paragraph_id,
                    "end_paragraph_id": span.end_paragraph_id,
                    "confidence": span.confidence,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                },
            )
        )
    return samples


def build_role_samples(mask_samples: list[MaskSample]) -> list[RoleSample]:
    role_samples: list[RoleSample] = []
    for idx, sample in enumerate(mask_samples):
        context = (
            sample.prompt.replace(f"[MASK: {sample.character}的反应]", "")
            .replace(f"[MASK: {sample.character}的局部反应]", "")
            .strip()
        )
        role_samples.append(
            RoleSample(
                id=f"role-{idx:08d}",
                label=sample.character,
                context=context,
                behavior=sample.target,
                chapter_id=sample.chapter_id,
                source=sample.source,
            )
        )
    return role_samples


def build_none_role_samples(
    paragraphs: list[Paragraph],
    *,
    aliases: dict[str, str],
    count: int,
    seed: int = 42,
    rejected_spans: Optional[list[CandidateSpan]] = None,
    min_chars: int = 12,
    max_chars: int = 240,
) -> list[RoleSample]:
    rng = random.Random(seed)
    alias_names = set(aliases)
    samples: list[RoleSample] = []

    for span in rejected_spans or []:
        text = span.text.strip()
        if _valid_none_behavior(text, min_chars, max_chars):
            samples.append(
                RoleSample(
                    id=f"role-none-{len(samples):08d}",
                    label="none",
                    context="",
                    behavior=text,
                    chapter_id=span.chapter_id,
                    source={
                        "kind": "llm_rejected",
                        "start_paragraph_id": span.start_paragraph_id,
                        "end_paragraph_id": span.end_paragraph_id,
                        "rejected_character": span.character,
                    },
                )
            )

    paragraph_candidates = [
        p
        for p in paragraphs
        if _valid_none_behavior(p.text, min_chars, max_chars)
        and not any(alias in p.text for alias in alias_names)
    ]
    rng.shuffle(paragraph_candidates)
    for paragraph in paragraph_candidates:
        if len(samples) >= count:
            break
        samples.append(
            RoleSample(
                id=f"role-none-{len(samples):08d}",
                label="none",
                context="",
                behavior=paragraph.text,
                chapter_id=paragraph.chapter_id,
                source={"kind": "non_target_paragraph", "paragraph_id": paragraph.paragraph_id},
            )
        )

    rng.shuffle(samples)
    return samples[:count]


def split_items(items: list[T], seed: int = 42, val_ratio: float = 0.1, test_ratio: float = 0.1) -> dict[str, list[T]]:
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    test_n = int(n * test_ratio)
    val_n = int(n * val_ratio)
    return {
        "train": shuffled[: n - val_n - test_n],
        "val": shuffled[n - val_n - test_n : n - test_n],
        "test": shuffled[n - test_n :],
    }


def write_jsonl(path: Path, items: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_json(), ensure_ascii=False) + "\n")


def write_stats(path: Path, spans: list[CandidateSpan], characters: list[str]) -> None:
    counts = defaultdict(int)
    type_counts = defaultdict(int)
    for span in spans:
        counts[span.character] += 1
        type_counts[span.span_type] += 1
    path.write_text(
        json.dumps(
            {
                "characters": characters,
                "span_count": len(spans),
                "by_character": dict(sorted(counts.items(), key=lambda item: item[1], reverse=True)),
                "by_type": dict(type_counts),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _paragraph_index(paragraphs: list[Paragraph]) -> dict[int, list[Paragraph]]:
    by_chapter: dict[int, list[Paragraph]] = defaultdict(list)
    for paragraph in paragraphs:
        by_chapter[paragraph.chapter_id].append(paragraph)
    return by_chapter


def _mix_span_types(spans: list[CandidateSpan], rng: random.Random, local_multiplier: int = 1) -> list[CandidateSpan]:
    buckets: dict[str, list[CandidateSpan]] = defaultdict(list)
    for span in spans:
        buckets[span.span_type].append(span)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    behavior = buckets["behavior"]
    dialogue = buckets["dialogue"]
    local = buckets["local"]
    target_dialogue = min(len(dialogue), max(1, int(len(behavior) * 0.28))) if behavior else len(dialogue)
    target_local = min(len(local), max(1, int(len(behavior) * 0.14))) if behavior else len(local)
    selected_local = local[:target_local]
    if local_multiplier > 1 and selected_local:
        selected_local = selected_local * local_multiplier
    mixed = behavior + dialogue[:target_dialogue] + selected_local
    rng.shuffle(mixed)
    return mixed


def _mask_prompt(chapter: list[Paragraph], span: CandidateSpan, before: int, after: int) -> str:
    start = max(0, span.start_paragraph_id - before)
    end = min(len(chapter), span.end_paragraph_id + after + 1)
    parts: list[str] = []
    for paragraph in chapter[start:end]:
        if paragraph.paragraph_id == span.start_paragraph_id:
            if span.span_type == "local" and span.start_char is not None and span.end_char is not None:
                masked = (
                    paragraph.text[: span.start_char]
                    + f"[MASK: {span.character}的局部反应]"
                    + paragraph.text[span.end_char :]
                )
                parts.append(masked)
            else:
                parts.append(f"[MASK: {span.character}的反应]")
        elif span.start_paragraph_id < paragraph.paragraph_id <= span.end_paragraph_id:
            continue
        else:
            parts.append(paragraph.text)
    return "\n\n".join(parts).strip()


def _valid_none_behavior(text: str, min_chars: int, max_chars: int) -> bool:
    text = text.strip()
    if len(text) < min_chars or len(text) > max_chars:
        return False
    if "[MASK:" in text:
        return False
    if not any(mark in text for mark in "。！？?!，,"):
        return False
    return True


def _trim_around_mask(prompt: str, max_chars: int) -> str:
    if max_chars <= 0 or len(prompt) <= max_chars:
        return prompt
    marker = "[MASK:"
    pos = prompt.find(marker)
    if pos < 0:
        return prompt[-max_chars:]
    half = max_chars // 2
    start = max(0, pos - half)
    end = min(len(prompt), start + max_chars)
    start = max(0, end - max_chars)
    trimmed = prompt[start:end].strip()
    if start > 0:
        trimmed = "..." + trimmed
    if end < len(prompt):
        trimmed = trimmed + "..."
    return trimmed
