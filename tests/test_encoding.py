"""Input encoding: truncation strategies and unknown-word handling (no model files needed)."""

import pytest

from app.predictor import (
    BERT_HEAD_TOKENS,
    BERT_MAX_LEN,
    BERT_TAIL_TOKENS,
    encode_for_bert,
    encode_for_bilstm,
    truncate_and_pad,
)


# ---------------- BiLSTM truncation ----------------

def test_head_keeps_first_tokens():
    ids = list(range(1, 601))
    assert truncate_and_pad(ids, "head", 512) == ids[:512]


def test_head_tail_keeps_first_and_last_halves():
    ids = list(range(1, 601))
    out = truncate_and_pad(ids, "head_tail", 256)
    assert out == ids[:128] + ids[-128:]
    assert len(out) == 256


@pytest.mark.parametrize("strategy", ["head", "head_tail"])
def test_short_sequence_is_right_padded(strategy):
    assert truncate_and_pad([5, 6, 7], strategy, 6) == [5, 6, 7, 0, 0, 0]


@pytest.mark.parametrize("strategy", ["head", "head_tail"])
def test_sequence_of_exact_length_is_unchanged(strategy):
    ids = list(range(1, 257))
    assert truncate_and_pad(ids, strategy, 256) == ids


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        truncate_and_pad([1, 2, 3], "tail", 2)


# ---------------- BiLSTM unknown words ----------------

VOCAB = {"chest": 1, "pain": 2, "radiating": 3}


def test_unknown_words_are_dropped_not_mapped():
    ids = encode_for_bilstm("Chest pain zzqx radiating", VOCAB, "head", 6)
    assert ids == [1, 2, 3, 0, 0, 0]


def test_text_is_lowercased_before_lookup():
    assert encode_for_bilstm("CHEST PAIN", VOCAB, "head", 2) == [1, 2]


def test_all_unknown_text_becomes_padding():
    assert encode_for_bilstm("zzqx qqzx", VOCAB, "head", 4) == [0, 0, 0, 0]


def test_truncation_applies_after_dropping_unknown_words():
    text = "zzqx " * 10 + "chest pain radiating " * 3
    ids = encode_for_bilstm(text, VOCAB, "head_tail", 4)
    assert ids == [1, 2, 2, 3]


# ---------------- BERT truncation ----------------

class FakeTokenizer:
    """Minimal stand-in for a Hugging Face tokenizer: one id per word, wrapped in [CLS]/[SEP]."""

    CLS, SEP = 101, 102

    def __call__(self, text, truncation=False, max_length=None):
        ids = [self.CLS] + [1000 + i for i, _ in enumerate(text.split())] + [self.SEP]
        if truncation and max_length is not None and len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.SEP]
        return {
            "input_ids": ids,
            "token_type_ids": [0] * len(ids),
            "attention_mask": [1] * len(ids),
        }


LONG_TEXT = " ".join(["word"] * 1000)   # 1002 ids with [CLS] and [SEP]


def test_bert_head_keeps_first_512():
    encoded = encode_for_bert(LONG_TEXT, FakeTokenizer(), "head")
    assert len(encoded["input_ids"]) == BERT_MAX_LEN
    assert encoded["input_ids"][:3] == [FakeTokenizer.CLS, 1000, 1001]


def test_bert_head_tail_keeps_first_128_and_last_384():
    tokenizer = FakeTokenizer()
    full = tokenizer(LONG_TEXT)["input_ids"]
    encoded = encode_for_bert(LONG_TEXT, tokenizer, "head_tail")

    assert encoded["input_ids"] == full[:BERT_HEAD_TOKENS] + full[-BERT_TAIL_TOKENS:]
    assert encoded["input_ids"][0] == FakeTokenizer.CLS
    assert encoded["input_ids"][-1] == FakeTokenizer.SEP
    for key in ("token_type_ids", "attention_mask"):
        assert len(encoded[key]) == BERT_MAX_LEN


@pytest.mark.parametrize("strategy", ["head", "head_tail"])
def test_bert_short_text_is_not_truncated(strategy):
    encoded = encode_for_bert("chest pain", FakeTokenizer(), strategy)
    assert encoded["input_ids"] == [FakeTokenizer.CLS, 1000, 1001, FakeTokenizer.SEP]


def test_bert_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        encode_for_bert("chest pain", FakeTokenizer(), "middle")
