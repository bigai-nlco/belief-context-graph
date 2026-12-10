"""Unit tests for EN + ZH offset-exact sentence segmentation."""
from __future__ import annotations

import pytest

from bcg.construct.hybrid.split import split_sentences as hybrid_split_sentences
from bcg.construct.unified.split import split_sentences as unified_split_sentences


@pytest.mark.parametrize("splitter", [unified_split_sentences, hybrid_split_sentences])
def test_chinese_sentence_splitting_without_spaces(splitter):
    text = (
        "目前已找到2021年土地出让收入峰值的初步交叉资料，但仍需用财政部/统计年鉴确认财政收入分母，"
        "并找到1998与2008可比口径以计算年均增速。下一步我将专门核验这些数字，同时寻找土地财政制度形成及房价/实体经济影响的研究原文。"
    )
    sents = splitter(text)
    assert [s.text for s in sents] == [
        "目前已找到2021年土地出让收入峰值的初步交叉资料，但仍需用财政部/统计年鉴确认财政收入分母，并找到1998与2008可比口径以计算年均增速。",
        "下一步我将专门核验这些数字，同时寻找土地财政制度形成及房价/实体经济影响的研究原文。",
    ]
    for s in sents:
        assert text[s.start : s.end] == s.text


@pytest.mark.parametrize("splitter", [unified_split_sentences, hybrid_split_sentences])
def test_chinese_quotes_decimals_urls_and_punctuation(splitter):
    text = (
        "官方数据为20.25万亿元（来自https://mof.gov.cn）。"
        "报告指出“1998…2008年增速较高。”"
        "这是否可比？需要核实！另外分母口径不同；必须单独标注。"
    )
    sents = splitter(text)
    assert [s.text for s in sents] == [
        "官方数据为20.25万亿元（来自https://mof.gov.cn）。",
        "报告指出“1998…2008年增速较高。”",
        "这是否可比？",
        "需要核实！",
        "另外分母口径不同；",
        "必须单独标注。",
    ]
    for s in sents:
        assert text[s.start : s.end] == s.text


@pytest.mark.parametrize("splitter", [unified_split_sentences, hybrid_split_sentences])
def test_single_vs_double_thinking_tags_yield_same_sentences(splitter):
    summary = (
        "**Gathering revenue statistics**\n\n"
        "I need official stats (8.7 trillion). I will check 1998 to 2008."
    )
    prose = "目前已找到2021年数据。下一步核验1998和2008口径。"
    two_tags = f"<thinking>\n{summary}\n</thinking>\n<thinking>\n{prose}\n</thinking>"
    one_tag = f"<thinking>\n{summary}\n\n{prose}\n</thinking>"

    s_two = splitter(two_tags)
    s_one = splitter(one_tag)
    assert [s.text for s in s_two] == [s.text for s in s_one]
    assert [s.text for s in s_one] == [
        "**Gathering revenue statistics**",
        "I need official stats (8.7 trillion).",
        "I will check 1998 to 2008.",
        "目前已找到2021年数据。",
        "下一步核验1998和2008口径。",
    ]
