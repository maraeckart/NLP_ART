"""Gradient x input saliency for a trained `separate` checkpoint: which tokens drive the decision between h1 and h2?

For every example both sequences "<s> O1 h O2 </s>" are scored. The explained quantity is the score difference
d = s(predicted hypothesis) - s(other hypothesis). Attribution of a token = gradient of d w.r.t. its word embedding,
times that embedding, summed over the hidden dimensions. Positive = evidence for the predicted hypothesis.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from project2.models import TransformerClassifier
from src.data import load_ds
from src.preprocessing import clean_text

CHECKPOINT_ROOT = ROOT / "checkpoints" / "project2"
RESULTS_DIR = ROOT / "project2" / "results"
SEGMENTS = ["o1", "h", "o2"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", required=True, help="W&B run id; checkpoint at checkpoints/project2/<init>/<run_id>/best.ckpt")
    p.add_argument("--init", required=True, choices=["random", "pretrained"])
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--limit", type=int, default=None, help="only the first N examples (quick check)")
    return p.parse_args()


def encode(ex: dict, hyp: str, tokenizer) -> tuple[torch.Tensor, list[str], list[str]]:
    """same text as build_inputs (separate), plus the segment (o1/h/o2) of every token"""
    o1, h, o2 = clean_text(ex["observation_1"]), clean_text(ex[hyp]), clean_text(ex["observation_2"])
    enc = tokenizer(f"{o1} {h} {o2}", return_offsets_mapping=True)
    h_start, o2_start = len(o1) + 1, len(o1) + 1 + len(h) + 1
    segs = []
    for start, end in enc["offset_mapping"]:
        if start == end:
            segs.append("special")
        else:
            segs.append("o1" if start < h_start else "h" if start < o2_start else "o2")
    return torch.tensor([enc["input_ids"]]), tokenizer.convert_ids_to_tokens(enc["input_ids"]), segs


def score(model, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """score of one sequence, computed from the word embeddings so that we get their gradient"""
    emb = model.encoder.embeddings.word_embeddings(input_ids).detach().requires_grad_()  # leaf: gradient is kept
    out = model.encoder(inputs_embeds=emb, attention_mask=torch.ones_like(input_ids))
    return model.classifier(out.last_hidden_state[:, 0]).squeeze(), emb


def explain(model, ex: dict, tokenizer, device: str) -> dict:
    seqs = [encode(ex, hyp, tokenizer) for hyp in ["hypothesis_1", "hypothesis_2"]]
    scores, embs = zip(*[score(model, ids.to(device)) for ids, _, _ in seqs])
    logits = torch.stack(scores)
    # same logits as the normal forward pass (padding-free, one sequence at a time)
    with torch.no_grad():
        ref = model({"input_ids": torch.nn.utils.rnn.pad_sequence([ids[0] for ids, _, _ in seqs], batch_first=True,
                                                                   padding_value=tokenizer.pad_token_id)[None].to(device),
                     "attention_mask": torch.nn.utils.rnn.pad_sequence([torch.ones_like(ids[0]) for ids, _, _ in seqs],
                                                                        batch_first=True)[None].to(device)})[0]
    assert torch.allclose(logits, ref, atol=1e-3), (logits, ref)

    pred = int(logits.argmax())
    (logits[pred] - logits[1 - pred]).backward()
    row = {"idx": ex["idx"], "label": ex["label"], "pred": pred + 1, "correct": pred + 1 == ex["label"],
           "p_h1": float(torch.softmax(logits.detach(), 0)[0])}
    shares = []
    for k, ((_, tokens, segs), emb) in enumerate(zip(seqs, embs), start=1):
        attr = (emb.grad[0] * emb[0]).sum(-1).detach().cpu().numpy()
        row[f"tokens_{k}"], row[f"segments_{k}"], row[f"attr_{k}"] = (json.dumps(tokens), json.dumps(segs),
                                                                       json.dumps(attr.round(5).tolist()))
        mass = {s: np.abs(attr[[g == s for g in segs]]).sum() for s in SEGMENTS}
        shares.append({s: mass[s] / sum(mass.values()) for s in SEGMENTS})
    for s in SEGMENTS:  # share of the absolute attribution per segment, mean over the two sequences
        row[f"share_{s}"] = float(np.mean([sh[s] for sh in shares]))
    return row


def main():
    args = parse_args()
    ckpt = torch.load(CHECKPOINT_ROOT / args.init / args.run_id / "best.ckpt", map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    assert hp["input_format"] == "separate", "saliency is implemented for the separate format only"
    model = TransformerClassifier(**hp)
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device).eval()  # eval: no dropout, deterministic attributions
    model.requires_grad_(False)  # only the input embeddings need a gradient
    tokenizer = AutoTokenizer.from_pretrained(hp["model_name"])

    examples = [dict(ex) | {"idx": i} for i, ex in enumerate(load_ds()[args.split])][: args.limit]
    rows = []
    for ex in tqdm(examples):
        rows.append(explain(model, ex, tokenizer, args.device))
    df = pd.DataFrame(rows)

    print(f"run {args.run_id} | init {hp['init']} | split {args.split} | acc {df.correct.mean():.3f}")
    print("share of |attribution| per segment (mean over examples):")
    print(df[[f"share_{s}" for s in SEGMENTS]].mean().round(3).to_string())
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"saliency_{hp['init']}-separate_{args.run_id}_{args.split}.csv"
    df.to_csv(out, index=False)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
