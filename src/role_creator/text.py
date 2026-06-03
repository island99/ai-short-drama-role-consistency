from __future__ import annotations

import re
from collections import Counter

from .models import Paragraph


CHAPTER_RE = re.compile(
    r"^\s*(第[一二三四五六七八九十百千万零〇\d]+[章节回卷集部].*|Chapter\s+\d+.*)\s*$",
    re.IGNORECASE,
)

QUOTE_RE = re.compile(r"[“\"](.{1,160}?)[”\"]")
SPEAKER_AFTER_RE = re.compile(r"[”\"]\s*([\u4e00-\u9fff]{2,4})\s*(?:说|道|问|答|喊|叫|笑道|低声道|冷声道)")
SPEAKER_BEFORE_RE = re.compile(r"([\u4e00-\u9fff]{2,4})\s*(?:说|道|问|答|喊|叫|笑道|低声道|冷声道)\s*[：:]?[“\"]")

ACTION_VERBS = (
    "说",
    "道",
    "问",
    "答",
    "喊",
    "叫",
    "看",
    "盯",
    "望",
    "瞧",
    "瞅",
    "见",
    "笑",
    "哭",
    "哭泣",
    "流泪",
    "落泪",
    "含泪",
    "拭泪",
    "叹",
    "叹气",
    "叹道",
    "皱眉",
    "红了脸",
    "变色",
    "发怔",
    "发呆",
    "沉默",
    "垂眼",
    "垂下",
    "抬眼",
    "低头",
    "抬头",
    "回头",
    "摇头",
    "点头",
    "转身",
    "起身",
    "站起",
    "坐下",
    "坐",
    "走",
    "来",
    "去",
    "进来",
    "出去",
    "上来",
    "起来",
    "拉",
    "搂",
    "扶",
    "跪",
    "拜",
    "推",
    "攥",
    "握",
    "拿",
    "递",
    "接",
    "丢",
    "摔",
    "打",
    "心想",
    "暗想",
    "想着",
    "想",
    "认为",
    "觉得",
    "疑心",
    "纳罕",
    "喜欢",
    "恼",
    "怒",
    "急",
    "怕",
    "怔",
)


def clean_text(text: str) -> str:
    text = text.replace("\ufeff", "")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_chapters(text: str) -> list[tuple[int, str]]:
    lines = text.splitlines()
    chapters: list[list[str]] = [[]]
    for line in lines:
        if CHAPTER_RE.match(line) and chapters[-1]:
            chapters.append([line])
        else:
            chapters[-1].append(line)
    return [(idx, "\n".join(chapter).strip()) for idx, chapter in enumerate(chapters) if "\n".join(chapter).strip()]


def split_paragraphs(chapters: list[tuple[int, str]]) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []
    for chapter_id, chapter in chapters:
        raw_parts = re.split(r"\n\s*\n|(?<=。)\n", chapter)
        paragraph_id = 0
        for part in raw_parts:
            text = part.strip()
            if not text:
                continue
            paragraphs.append(Paragraph(chapter_id=chapter_id, paragraph_id=paragraph_id, text=text))
            paragraph_id += 1
    return paragraphs


def discover_characters(paragraphs: list[Paragraph], limit: int = 20) -> list[str]:
    candidates: Counter[str] = Counter()
    for paragraph in paragraphs:
        text = paragraph.text
        for pattern in (SPEAKER_AFTER_RE, SPEAKER_BEFORE_RE):
            for match in pattern.finditer(text):
                candidates[match.group(1)] += 4
        for name in re.findall(r"([\u4e00-\u9fff]{2,4})(?=" + "|".join(map(re.escape, ACTION_VERBS)) + r")", text):
            candidates[name] += 1

    stopwords = {"他们", "她们", "我们", "你们", "这个", "那个", "什么", "自己", "男人", "女人", "少年", "少女"}
    names = [name for name, _ in candidates.most_common(limit * 2) if name not in stopwords]
    return names[:limit]
