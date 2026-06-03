from role_creator.dataset import build_mask_samples, build_role_samples
from role_creator.spans import recall_spans
from role_creator.text import clean_text, discover_characters, split_chapters, split_paragraphs


SAMPLE = """
第一章 雨夜

林晚盯着顾沉，声音发抖：“你到底瞒了我什么？”

顾沉垂下眼，指节一点点收紧。他想解释，最后只是冷冷地笑了一下：“你不是已经有答案了吗？”

谢洲推门进来，说：“够了，你们都冷静点。”
"""


def test_builds_mask_and_role_samples():
    text = clean_text(SAMPLE)
    paragraphs = split_paragraphs(split_chapters(text))
    characters = discover_characters(paragraphs)
    spans = recall_spans(paragraphs, characters)
    mask_samples = build_mask_samples(paragraphs, spans)
    role_samples = build_role_samples(mask_samples)

    assert "顾沉" in characters
    assert any(sample.character == "顾沉" for sample in mask_samples)
    assert all("[MASK:" in sample.prompt for sample in mask_samples)
    assert len(role_samples) == len(mask_samples)


def test_target_keeps_single_owner_sentence():
    text = clean_text(
        """
第一章

顾沉低声道：“别怕。”林晚摇头道：“我不信你。”谢洲推门进来，说：“够了。”
"""
    )
    paragraphs = split_paragraphs(split_chapters(text))
    spans = recall_spans(paragraphs, ["顾沉", "林晚", "谢洲"])

    targets = {(span.character, span.text) for span in spans if span.span_type != "local"}
    assert ("顾沉", "顾沉低声道：“别怕。”") in targets
    assert ("林晚", "林晚摇头道：“我不信你。”") in targets
    assert ("谢洲", "谢洲推门进来，说：“够了。”") in targets
    assert all(not (character == "顾沉" and "林晚摇头" in target) for character, target in targets)


def test_aliases_map_to_canonical_character():
    text = clean_text(
        """
第一章

林妹妹含泪笑道：“你又来哄我。”宝二爷叹气道：“我哪里敢。”
"""
    )
    paragraphs = split_paragraphs(split_chapters(text))
    spans = recall_spans(paragraphs, ["黛玉", "宝玉"], aliases={"林妹妹": "黛玉", "宝二爷": "宝玉", "黛玉": "黛玉", "宝玉": "宝玉"})
    targets = {(span.character, span.text) for span in spans if span.span_type != "local"}

    assert ("黛玉", "林妹妹含泪笑道：“你又来哄我。”") in targets
    assert ("宝玉", "宝二爷叹气道：“我哪里敢。”") in targets
