from __future__ import annotations

import re
from typing import Optional

from .models import CandidateSpan, Paragraph
from .text import ACTION_VERBS, QUOTE_RE


LOCAL_RE = re.compile(
    r"(冷冷|淡淡|轻轻|缓缓|默默|忙忙|连忙|急忙|"
    r"沉默|皱眉|垂眼|抬眼|低头|抬头|回头|摇头|点头|"
    r"攥紧|握紧|拉着|搂着|扶着|站起|起身|坐下|跪下|"
    r"苦笑|冷笑|微笑|含泪|流泪|落泪|拭泪|哭道|笑道|"
    r"低声|颤声|叹道|叹气|红了脸|发怔|发呆)"
)
SENTENCE_RE = re.compile(r".+?[。！？?!][”\"]?|.+$")
SPEECH_VERBS = r"说|道|问|答|喊|叫|笑道|低声道|冷声道|摇头道|点头道"
PRE_OWNER_CHARS = "向对问回与同叫过劝和"


def recall_spans(
    paragraphs: list[Paragraph],
    characters: list[str],
    aliases: Optional[dict[str, str]] = None,
    min_chars: int = 8,
    max_chars: int = 400,
) -> list[CandidateSpan]:
    spans: list[CandidateSpan] = []
    alias_to_character = aliases or {name: name for name in characters}
    alias_set = set(alias_to_character)

    for idx, paragraph in enumerate(paragraphs):
        text = paragraph.text
        explicit_aliases = [name for name in alias_set if name in text]
        speakers = _speakers(text, alias_set)
        actors = _actors(text, alias_set)
        owners = list(dict.fromkeys(speakers + actors))

        for owner_alias in owners:
            owner = alias_to_character[owner_alias]
            owner_texts = _extract_owner_texts(text, owner_alias, alias_set)
            for owner_text in owner_texts:
                if not _is_valid_span(owner_text, min_chars, max_chars):
                    continue
                span_type = "dialogue" if owner_alias in speakers and len(QUOTE_RE.findall(owner_text)) == 1 and len(owner_text) <= 180 else "behavior"
                spans.append(
                    CandidateSpan(
                        character=owner,
                        span_type=span_type,
                        chapter_id=paragraph.chapter_id,
                        start_paragraph_id=paragraph.paragraph_id,
                        end_paragraph_id=paragraph.paragraph_id,
                        text=owner_text,
                        confidence=0.85 if owner_alias in speakers else 0.65,
                    )
                )

        # Merge a named action paragraph with the following pronoun/dialogue paragraph.
        if explicit_aliases and idx + 1 < len(paragraphs):
            nxt = paragraphs[idx + 1]
            next_explicit = [name for name in alias_set if name in nxt.text]
            next_speakers = _speakers(nxt.text, alias_set)
            same_owner_continuation = not next_explicit and not next_speakers and re.search(r"^(他|她|其人|那人)", nxt.text)
            if nxt.chapter_id == paragraph.chapter_id and same_owner_continuation:
                merged = f"{text}\n{nxt.text}"
                if _is_valid_span(merged, min_chars, max_chars):
                    spans.append(
                        CandidateSpan(
                            character=alias_to_character[explicit_aliases[0]],
                            span_type="behavior",
                            chapter_id=paragraph.chapter_id,
                            start_paragraph_id=paragraph.paragraph_id,
                            end_paragraph_id=nxt.paragraph_id,
                            text=merged,
                            confidence=0.6,
                        )
                    )

        for match in LOCAL_RE.finditer(text):
            owner_alias = owners[0] if owners else None
            if owner_alias:
                spans.append(
                    CandidateSpan(
                        character=alias_to_character[owner_alias],
                        span_type="local",
                        chapter_id=paragraph.chapter_id,
                        start_paragraph_id=paragraph.paragraph_id,
                        end_paragraph_id=paragraph.paragraph_id,
                        text=match.group(0),
                        confidence=0.5,
                        start_char=match.start(),
                        end_char=match.end(),
                    )
                )

    return _dedupe(spans)


def _speakers(text: str, char_set: set[str]) -> list[str]:
    speakers: list[str] = []
    for name in char_set:
        escaped = re.escape(name)
        if re.search(rf"[”\"]\s*{escaped}\s*(?:{SPEECH_VERBS})", text):
            speakers.append(name)
        elif re.search(rf"{escaped}\s*(?:{SPEECH_VERBS})\s*[：:]?[“\"]", text):
            speakers.append(name)
    return list(dict.fromkeys(speakers))


def _actors(text: str, char_set: set[str]) -> list[str]:
    return list(dict.fromkeys(name for _, name in _owner_matches(text, char_set)))


def _extract_owner_texts(text: str, owner: str, char_set: set[str]) -> list[str]:
    sentences = _sentences(text)
    hits = [i for i, sentence in enumerate(sentences) if _sentence_mentions_owner(sentence, owner, char_set)]
    if not hits:
        return []

    texts: list[str] = []
    for i in hits:
        sentence = sentences[i]
        if _other_character_count(sentence, owner, char_set) > 1:
            continue
        owner_clause = _trim_to_single_owner_clause(sentence, owner, char_set)
        if not owner_clause:
            continue
        selected = [owner_clause]

        # Keep a short pronoun continuation only when no other named character enters.
        if i + 1 < len(sentences):
            nxt = sentences[i + 1]
            if re.match(r"^\s*(他|她|其人|那人)", nxt) and _other_character_count(nxt, owner, char_set) == 0:
                selected.append(nxt)
        texts.append("".join(selected).strip())

    return texts


def _sentences(text: str) -> list[str]:
    return [match.group(0).strip() for match in SENTENCE_RE.finditer(text) if match.group(0).strip()]


def _sentence_mentions_owner(sentence: str, owner: str, char_set: set[str]) -> bool:
    if owner not in sentence:
        return False
    return _primary_owner(sentence, char_set) == owner


def _primary_owner(sentence: str, char_set: set[str]) -> Optional[str]:
    matches = _owner_matches(sentence, char_set)
    if not matches:
        return None
    return matches[0][1]


def _trim_to_single_owner_clause(sentence: str, owner: str, char_set: set[str]) -> Optional[str]:
    matches = _owner_matches(sentence, char_set)
    owner_positions = [pos for pos, name in matches if name == owner]
    if not owner_positions:
        return None
    start = owner_positions[0]
    end = len(sentence)
    for pos, name in matches:
        if pos > start and name != owner:
            end = pos
            break
    return sentence[start:end].strip()


def _owner_matches(sentence: str, char_set: set[str]) -> list[tuple[int, str]]:
    matches: list[tuple[int, str]] = []
    verb_pattern = "|".join(map(re.escape, ACTION_VERBS))
    for name in char_set:
        escaped = re.escape(name)
        for pattern in (
            rf"[”\"]\s*({escaped})\s*(?:{SPEECH_VERBS})",
            rf"(?<![{PRE_OWNER_CHARS}])({escaped})[\u4e00-\u9fff]{{0,3}}?(?:{SPEECH_VERBS})\s*[：:]?[“\"]",
            rf"(?<![{PRE_OWNER_CHARS}])({escaped})[\u4e00-\u9fff]{{0,3}}?(?={verb_pattern})",
        ):
            for match in re.finditer(pattern, sentence):
                matches.append((match.start(1), name))
    matches.sort(key=lambda item: item[0])
    return matches


def _other_character_count(text: str, owner: str, char_set: set[str]) -> int:
    return sum(1 for name in char_set if name != owner and name in text)


def _is_valid_span(text: str, min_chars: int, max_chars: int) -> bool:
    length = len(text)
    if length < min_chars or length > max_chars:
        return False
    if not re.search(r"[“”\"。！？?!，,]", text):
        return False
    if len(QUOTE_RE.findall(text)) >= 4:
        return False
    return True


def _dedupe(spans: list[CandidateSpan]) -> list[CandidateSpan]:
    seen: set[tuple] = set()
    unique: list[CandidateSpan] = []
    for span in spans:
        key = (span.character, span.span_type, span.chapter_id, span.start_paragraph_id, span.text, span.start_char)
        if key not in seen:
            seen.add(key)
            unique.append(span)
    return unique
