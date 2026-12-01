"""Find the largest batch size for the Transformer that fits into GPU memory (same approach as project 1)"""
import argparse
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from project2.models import TransformerClassifier
from project2.preprocessing import INPUT_FORMATS, TransformerDataModule

MODEL_NAME = "roberta-base"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_format", default="separate", choices=INPUT_FORMATS)
    p.add_argument("--precision", default="bf16-mixed", choices=["32-true", "bf16-mixed", "16-mixed"])
    p.add_argument("--device", default="cuda", help="cuda on GPUHub (cpu only to test the script)")
    p.add_argument("--max_batch_size", type=int, default=1024, help="upper limit")
    return p.parse_args()


def fits(model, optimizer, batch_size: int, n_seq: int, max_len: int, vocab_size: int, device: str,
         precision: str) -> bool:
    """Forward + backward + optimizer step on a worst-case batch: all sequences have the maximum length."""
    input_ids = torch.randint(3, vocab_size, (batch_size, n_seq, max_len), device=device)
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    target = torch.zeros(batch_size, dtype=torch.long, device=device)
    dtype = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}.get(precision)
    autocast = torch.autocast(device_type="cuda", dtype=dtype) if dtype and device == "cuda" else nullcontext()
    try:
        with autocast:
            loss = model.loss_fn(model(batch), target)
        loss.backward()
        optimizer.step()  # AdamW allocates its state (2 values per parameter) on the first step
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        optimizer.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    args = parse_args()
    dm = TransformerDataModule(MODEL_NAME, input_format=args.input_format)
    dm.setup("fit")
    train = dm.datasets["train"]
    max_len = max(len(ids) for sample in train for ids in sample["input_ids"])  # longest train sequence
    n_seq = len(train[0]["input_ids"])  # 2, or 1 for joint
    print(f"worst case: {n_seq} sequence(s) per sample, each {max_len} tokens | precision {args.precision}")

    model = TransformerClassifier(MODEL_NAME, init="random", input_format=args.input_format, clf_hidden_dim=256,
                                  dropout=0.1, lr=1e-5, weight_decay=0.01, warmup_ratio=0.1).to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    check = partial(fits, model, optimizer, n_seq=n_seq, max_len=max_len, vocab_size=dm.tokenizer.vocab_size,
                    device=args.device, precision=args.precision)

    # double until it no longer fits
    good, bad, size = 0, None, 16
    while size <= args.max_batch_size:
        if not check(size):
            bad = size
            break
        print(f"  {size:>5}: fits")
        good, size = size, size * 2
    # binary search between the last size that fit and the first that did not
    while bad is not None and bad - good > 1:
        mid = (good + bad) // 2
        if check(mid):
            good = mid
        else:
            bad = mid
    print(f"largest batch size that fits: {good} -> {-(-len(train) // good)} updates per epoch "
          f"(train set {len(train)} samples)")


if __name__ == "__main__":
    main()
