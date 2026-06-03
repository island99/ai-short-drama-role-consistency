from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Optional


SpanType = Literal["behavior", "dialogue", "local"]


@dataclass(frozen=True)
class Paragraph:
    chapter_id: int
    paragraph_id: int
    text: str


@dataclass(frozen=True)
class CandidateSpan:
    character: str
    span_type: SpanType
    chapter_id: int
    start_paragraph_id: int
    end_paragraph_id: int
    text: str
    confidence: float
    start_char: Optional[int] = None
    end_char: Optional[int] = None


@dataclass(frozen=True)
class MaskSample:
    id: str
    character: str
    span_type: SpanType
    prompt: str
    target: str
    chapter_id: int
    source: dict

    def to_json(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RoleSample:
    id: str
    label: str
    context: str
    behavior: str
    chapter_id: int
    source: dict

    def to_json(self) -> dict:
        return asdict(self)
