"""Evaluate a trained checkpoint on modified inputs: does the model use the observations, is it order-invariant?"""
import argparse
import re
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import wandb
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from project2.models import TransformerClassifier
from project2.preprocessing import build_inputs, collate
from src.data import load_ds

WANDB_PATH = "mara-eckart-nlp/art-p2"
CHECKPOINT_ROOT = ROOT / "checkpoints" / "project2"
RESULTS_DIR = ROOT / "project2" / "results"
TEST_LIKE_MIN_DIFF = 5  


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", required=True, help="W&B run id; checkpoint at checkpoints/project2/<init>/<run_id>/best.ckpt")
    p.add_argument("--init", required=True, choices=["random", "pretrained"])
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--limit", type=int, default=None, help="only the first N examples (quick check)")
    p.add_argument("--no_check_wandb", dest="check_wandb", action="store_false",
                   help="skip comparing the original accuracy with best_val_acc in W&B")
    return p.parse_args()


def n_diff_words(h1: str, h2: str) -> int:
    w1, w2 = set(re.findall(r"\w+", h1.lower())), set(re.findall(r"\w+", h2.lower()))
    return len(w1 ^ w2)


def make_variants(examples: list[dict]) -> dict[str, list[dict]]:
    """Same examples with one part of the input changed"""
    n = len(examples)
    other = [examples[(i + n // 2) % n] for i in range(n)]  # observations of a different story
    return {
        "original": examples,
        "no_obs": [ex | {"observation_1": "", "observation_2": ""} for ex in examples],
        "shuffled_obs": [ex | {"observation_1": o["observation_1"], "observation_2": o["observation_2"]}
                         for ex, o in zip(examples, other)],
        "swap_h": [ex | {"hypothesis_1": ex["hypothesis_2"], "hypothesis_2": ex["hypothesis_1"], "target": 1 - ex["target"]}
                   for ex in examples],
    }


def encode(examples: list[dict], tokenizer, input_format: str) -> list[dict]:
    sep = tokenizer.sep_token * 2
    samples = []
    for ex in examples:
        texts = build_inputs(ex, input_format, sep)
        texts = [(" ".join(text.split()), pair) for text, pair in texts]  # no extra spaces where an observation was removed
        samples.append({"input_ids": [tokenizer(text, pair)["input_ids"] for text, pair in texts], "target": ex["target"]})
    return samples


@torch.no_grad()
def predict(model, samples: list[dict], pad_id: int, batch_size: int, device: str) -> np.ndarray:
    loader = DataLoader(samples, batch_size=batch_size, collate_fn=partial(collate, pad_id=pad_id))
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            preds.append(model(batch).argmax(dim=-1).cpu())
    return torch.cat(preds).numpy()


def main():
    args = parse_args()
    ckpt = torch.load(CHECKPOINT_ROOT / args.init / args.run_id / "best.ckpt", map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    model = TransformerClassifier(**hp)  # pretrained: downloads roberta-base once, then overwritten by the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(hp["model_name"])
    print(f"run {args.run_id} | init {hp['init']} | input_format {hp['input_format']} | split {args.split}")

    examples = [dict(ex) for ex in load_ds()[args.split]][: args.limit]
    target = np.array([ex["target"] for ex in examples])
    test_like = np.array([n_diff_words(ex["hypothesis_1"], ex["hypothesis_2"]) > TEST_LIKE_MIN_DIFF for ex in examples])

    preds, rows = {}, []
    for name, variant in make_variants(examples).items():
        preds[name] = predict(model, encode(variant, tokenizer, hp["input_format"]), tokenizer.pad_token_id,
                              args.batch_size, args.device)
        variant_target = 1 - target if name == "swap_h" else target
        correct = preds[name] == variant_target
        rows.append({"variant": name, "acc": correct.mean(), f"acc_test_like (n={test_like.sum()})": correct[test_like].mean()})
    # swap_h: the same answer should be chosen, so the predicted index has to flip
    flip_rate = (preds["swap_h"] != preds["original"]).mean()

    # right checkpoint? original val accuracy has to match best_val_acc that training logged for this run
    if args.split == "validation" and args.limit is None and args.check_wandb:
        logged = wandb.Api().run(f"{WANDB_PATH}/{args.run_id}").summary["best_val_acc"]
        acc = rows[0]["acc"]
        print(f"check: original val acc {acc:.3f} | best_val_acc in W&B {logged:.3f}")
        assert abs(acc - logged) <= 0.005, "checkpoint does not reproduce the logged result (wrong run or weights?)"

    results = pd.DataFrame(rows).round(3)
    print(results.to_string(index=False))
    print(f"swap_h: prediction flips in {flip_rate:.1%} of examples (100% = order-invariant)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"ablation_{hp['init']}-{hp['input_format']}_{args.run_id}_{args.split}.csv"
    results.assign(run_id=args.run_id, init=hp["init"], input_format=hp["input_format"], swap_flip_rate=flip_rate).to_csv(out, index=False)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
