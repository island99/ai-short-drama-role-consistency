from __future__ import annotations

from dataclasses import replace
from typing import Optional

from .llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_text
from .models import CandidateSpan, Paragraph


REFINE_SYSTEM = "你是一个严谨的中文小说数据标注助手，只能复制原文，不能改写。"


def refine_spans_with_llm(
    paragraphs: list[Paragraph],
    spans: list[CandidateSpan],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str = "EMPTY",
    timeout: float = 120,
    limit: int = 0,
    max_context_chars: int = 1600,
    max_output_chars: int = 240,
    progress_every: int = 10,
    rejected_out: Optional[list[CandidateSpan]] = None,
) -> list[CandidateSpan]:
    by_key = {(p.chapter_id, p.paragraph_id): p.text for p in paragraphs}
    refined: list[CandidateSpan] = []
    selected = spans if limit <= 0 else spans[:limit]

    for index, span in enumerate(selected, start=1):
        raw_context = by_key.get((span.chapter_id, span.start_paragraph_id), span.text)
        context = _trim_context(raw_context, span.text, max_context_chars)
        try:
            result = refine_one_span(
                span,
                context,
                base_url=base_url,
                model=model,
                api_key=api_key,
                timeout=timeout,
                max_output_chars=max_output_chars,
            )
        except RuntimeError as exc:
            print(f"llm_refine skipped index={index} error={exc}", flush=True)
            result = None
        if result:
            refined.append(result)
        elif rejected_out is not None:
            rejected_out.append(span)
        if progress_every > 0 and index % progress_every == 0:
            print(f"llm_refine processed={index} kept={len(refined)}", flush=True)

    if limit > 0 and limit < len(spans):
        refined.extend(spans[limit:])
    return refined


def refine_one_span(
    span: CandidateSpan,
    context: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str = "EMPTY",
    timeout: float = 120,
    max_output_chars: int = 240,
) -> Optional[CandidateSpan]:
    prompt = build_refine_prompt(span.character, context, span.text)
    text = chat_text(
        prompt,
        base_url=base_url,
        model=model,
        api_key=api_key,
        system=REFINE_SYSTEM,
        temperature=0.0,
        max_tokens=512,
        timeout=timeout,
    ).strip()
    text = _clean_response(text)
    if not text or text == "NONE":
        return None
    if max_output_chars > 0 and len(text) > max_output_chars:
        return None
    if text not in context:
        return None
    return replace(span, text=text, confidence=min(0.99, span.confidence + 0.1), start_char=None, end_char=None)


def build_refine_prompt(character: str, context: str, candidate: str) -> str:
    return f"""请从【原文】中抽取只属于角色“{character}”的行为片段。

行为片段可以包含：
- 台词：说、问、答、笑道等
- 表情：笑、哭、皱眉、叹气、红了脸等
- 动作：坐下、站起、走、拉、摇头、点头等
- 想法：心想、认为、觉得、疑心等

要求：
1. 只能复制【原文】里的连续原文片段，不要改写。
2. 片段主体必须是“{character}”。
3. 不要包含其他角色的独立动作、表情、想法、台词。
4. 如果候选不属于“{character}”，或无法裁剪成单角色片段，只输出 NONE。
5. 只输出抽取结果或 NONE，不要解释。

【原文】
{context}

【候选】
{candidate}
"""


def _clean_response(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
    for prefix in ("抽取结果：", "结果："):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text.strip(" \n\r\t\"“”")


def _trim_context(context: str, candidate: str, max_chars: int) -> str:
    if max_chars <= 0 or len(context) <= max_chars:
        return context
    pos = context.find(candidate)
    if pos < 0:
        pos = 0
    half = max_chars // 2
    start = max(0, pos - half)
    end = min(len(context), start + max_chars)
    start = max(0, end - max_chars)
    text = context[start:end].strip()
    if start > 0:
        text = "..." + text
    if end < len(context):
        text = text + "..."
    return text
