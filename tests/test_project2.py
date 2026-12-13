"""Unit tests for project 2: input formats, batching, models, LLM answer parsing, saliency segments.

Run from the repository root: pytest tests
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from project2.explain_saliency import encode
from project2.llm_prompting import answer_prob, build_messages, make_variant, parse_answer, pick_shots
from project2.models import TransformerClassifier
from project2.preprocessing import build_inputs, collate
from src.preprocessing import clean_text

EX = {"observation_1": "Tom went  to the store.", "observation_2": "He came home with milk.",
      "hypothesis_1": "Tom bought milk.", "hypothesis_2": "Tom didnt buy anything.", "label": 1, "target": 0}
SEP = "</s></s>"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("roberta-base")


def make_model(architecture: str) -> TransformerClassifier:
    torch.manual_seed(0)
    model = TransformerClassifier("roberta-base", "random", "separate", clf_hidden_dim=16, dropout=0.1, lr=1e-5,
                                  weight_decay=0.1, warmup_ratio=0.1, encoder_dropout=0.1, architecture=architecture)
    return model.eval()


def batch_for(ex: dict, tokenizer, architecture: str) -> dict:
    ids = [tokenizer(text, pair)["input_ids"] for text, pair in build_inputs(ex, "separate", SEP, architecture)]
    return collate([{"input_ids": ids, "target": ex["target"]}], pad_id=tokenizer.pad_token_id)


# preprocessing

def test_clean_text_fixes_spaces_and_apostrophes():
    assert clean_text("Tom didnt  go.\n") == "Tom didn't go."
    assert clean_text("it’s") == "it's"


def test_input_formats():
    o1, o2, h1, h2 = "Tom went to the store.", "He came home with milk.", "Tom bought milk.", "Tom didn't buy anything."
    assert build_inputs(EX, "separate", SEP) == [(f"{o1} {h1} {o2}", None), (f"{o1} {h2} {o2}", None)]
    assert build_inputs(EX, "h_only", SEP) == [(h1, None), (h2, None)]
    assert build_inputs(EX, "joint", SEP) == [(SEP.join([o1, h1, h2, o2]), None)]
    assert build_inputs(EX, "separate", SEP, "bi") == [(f"{o1} {o2}", None), (h1, None), (h2, None)]
    with pytest.raises(AssertionError):
        build_inputs(EX, "joint", SEP, "bi")  # bi-encoder only with separate


def test_collate_pads_and_masks():
    batch = collate([{"input_ids": [[0, 5, 2], [0, 5, 6, 7, 2]], "target": 1}], pad_id=1)
    assert batch["input_ids"].shape == (1, 2, 5)
    assert batch["attention_mask"][0, 0].tolist() == [1, 1, 1, 0, 0]
    assert batch["input_ids"][0, 0, 3:].tolist() == [1, 1]
    assert batch["target"].tolist() == [1]


# models

@pytest.mark.parametrize("architecture", ["cross", "bi"])
def test_model_scores_each_hypothesis_independently_of_position(tokenizer, architecture):
    """swapping h1 and h2 must swap the two logits: no position bias by construction"""
    model = make_model(architecture)
    swapped = EX | {"hypothesis_1": EX["hypothesis_2"], "hypothesis_2": EX["hypothesis_1"]}
    with torch.no_grad():
        logits = model(batch_for(EX, tokenizer, architecture))[0]
        logits_swapped = model(batch_for(swapped, tokenizer, architecture))[0]
    assert logits.shape == (2,)
    assert torch.allclose(logits, logits_swapped.flip(0), atol=1e-5)


def test_padding_does_not_change_scores(tokenizer):
    """a sequence scores the same alone and next to a longer one in the same batch"""
    model = make_model("cross")
    short = EX | {"hypothesis_2": EX["hypothesis_1"]}  # both sequences have the same length: no padding
    long = EX | {"hypothesis_2": EX["hypothesis_1"] + " Then he went home and drank all of it at once."}
    with torch.no_grad():
        alone = model(batch_for(short, tokenizer, "cross"))[0, 0]
        padded = model(batch_for(long, tokenizer, "cross"))[0, 0]
    assert torch.allclose(alone, padded, atol=1e-4)


def test_bi_encoder_head_sees_only_cls_vectors():
    model = make_model("bi")
    cls = torch.randn(4, 3, model.encoder.config.hidden_size)
    assert model.bi_scores(cls).shape == (4, 2)
    assert model.classifier.linear1.in_features == 4 * model.encoder.config.hidden_size


# LLM prompting

@pytest.mark.parametrize("reply, expected", [
    ("Answer: 1", 0), ("Answer: 2", 1), ("**Answer: 2**", 1), ("Answer: **1**", 0), ("2", 1),
    ("Hypothesis 1 fits ... Answer: 1. Wait, Answer: 2", 1),  # last answer counts
    ("<think>Answer: 1 maybe</think>Answer: 2", 1),  # reasoning is ignored
    ("I am not sure.", None), ("<think>Answer: 1</think>", None),
])
def test_parse_answer(reply, expected):
    assert parse_answer(reply) == expected


def test_answer_prob_renormalizes_over_both_digits():
    tokens = [("Answer", {}), (":", {}), (" 1", {" 1": np.log(0.6), " 2": np.log(0.2), " The": np.log(0.2)})]
    assert answer_prob(tokens) == pytest.approx(0.75)  # 0.6 / (0.6 + 0.2)
    assert answer_prob([("1", {"1": 0.0})]) is None  # digit without "Answer:" before it


def test_few_shot_examples_are_balanced_and_fixed():
    class Train(list):  # like a datasets.Dataset: train["target"] and train[i]
        def __getitem__(self, key):
            return [ex[key] for ex in self] if isinstance(key, str) else list.__getitem__(self, key)
    train = Train({"target": t, "id": i} for i, t in enumerate([0] * 10 + [1] * 10))
    shots = pick_shots(train, 4)
    assert sorted(s["target"] for s in shots) == [0, 0, 1, 1]
    assert shots == pick_shots(train, 4)  # same examples in every run


def test_shuffled_obs_keeps_hypotheses_and_changes_story():
    examples = [EX | {"observation_1": f"o1 {i}", "observation_2": f"o2 {i}"} for i in range(4)]
    shuffled = make_variant(examples, "shuffled_obs")
    for ex, sh in zip(examples, shuffled):
        assert (sh["hypothesis_1"], sh["hypothesis_2"], sh["label"]) == (ex["hypothesis_1"], ex["hypothesis_2"], ex["label"])
        assert sh["observation_1"] != ex["observation_1"]


def test_h_only_prompt_hides_the_story():
    args = SimpleNamespace(template="basic", variant="h_only", reasoning="plain")
    text = " ".join(m["content"] for m in build_messages(EX, [], args))
    assert EX["observation_1"] not in text and EX["hypothesis_1"] in text


# saliency

def test_saliency_segments(tokenizer):
    ids, tokens, segs = encode([("o1", "Tom went home."), ("h", "He was tired."), ("o2", "He slept.")], tokenizer)
    words = {s: "".join(t for t, g in zip(tokens, segs) if g == s).replace("Ġ", " ").strip() for s in ["o1", "h", "o2"]}
    assert words == {"o1": "Tom went home.", "h": "He was tired.", "o2": "He slept."}
    assert segs[0] == segs[-1] == "special"
    assert ids.shape == (1, len(tokens))
