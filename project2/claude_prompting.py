import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import anthropic
import numpy as np
import pandas as pd
import wandb
from tqdm import tqdm

from project2.llm_prompting import (RESULTS_DIR, TEST_LIKE_MIN_DIFF, WANDB_ENTITY, WANDB_PROJECT, build_messages,
                                    n_diff_words, parse_answer, pick_shots, sampling, select_examples)
from src.data import load_ds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--template", default="basic", choices=["basic", "structured"])
    p.add_argument("--prompt", default="few_shot", choices=["zero_shot", "few_shot"])
    p.add_argument("--n_shots", type=int, default=4)
    p.add_argument("--cot", action="store_true", help="prompted chain of thought")
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--sample", type=int, default=200, help="random subset of N examples, same as llm_prompting.py --sample")
    p.add_argument("--limit", type=int, default=None, help="only the first N examples (quick check)")
    p.add_argument("--workers", type=int, default=4, help="parallel requests")
    p.add_argument("--allow_thinking", action="store_true",
                   help="for models whose thinking cannot be switched off: let them think (more tokens, more cost)")
    p.add_argument("--tags", nargs="*", default=[])
    args = p.parse_args()
    args.reasoning = "cot" if args.cot else "plain"
    args.variant = "original"  # build_messages from llm_prompting.py expects it
    args.thinking = False
    return args


def no_thinking_config(client: anthropic.Anthropic, model: str) -> dict:
    """setting that turns thinking off for this model (models differ), found with one tiny request per option.
    "between_tools" only thinks between tool calls, and no tools are used here"""
    for option in ({"type": "disabled"}, {"type": "between_tools"}):
        try:
            client.messages.create(model=model, max_tokens=5, thinking=option, messages=[{"role": "user", "content": "Hi"}])
            print(f"thinking setting for {model}: {option}")
            return {"thinking": option}
        except anthropic.BadRequestError as e:
            print(f"{option} not accepted: {e.message[:120]}")
    print(f"no thinking setting accepted, using the model default for {model}")
    return {}


def ask_claude(client: anthropic.Anthropic, messages: list[dict], args) -> tuple[str, str, bool]:
    """(reply text, stop reason, whether the model thought first); system prompt as separate parameter,
    the rest (few-shot turns + question) as conversation"""
    # same answer length as for Qwen: 10 tokens (plain) or 1024 (CoT). Sampling settings such as temperature
    # cannot be set for current Claude models. No thinking before the answer, as for Qwen without --thinking
    max_tokens = 8000 if args.default_thinking else sampling(args)["max_tokens"]  # thinking needs room to finish
    response = client.messages.create(model=args.model, max_tokens=max_tokens, **args.thinking_config,
                                      system=messages[0]["content"], messages=messages[1:])
    text = "".join(block.text for block in response.content if block.type == "text")
    thought = any(block.type in ("thinking", "redacted_thinking") for block in response.content)
    return text, response.stop_reason, thought


def run_name(args) -> str:
    parts = [args.model, args.template, args.prompt] + (["cot"] if args.cot else [])
    parts += [f"n{args.sample}"] if args.sample else []
    parts += ["default-thinking"] if args.default_thinking else []
    return "_".join(parts + args.tags)


def main():
    args = parse_args()
    ds = load_ds()
    examples = select_examples(ds[args.split], args)
    shots = pick_shots(ds["train"], args.n_shots) if args.prompt == "few_shot" else []
    target = np.array([ex["target"] for ex in examples])
    test_like = np.array([n_diff_words(ex["hypothesis_1"], ex["hypothesis_2"]) > TEST_LIKE_MIN_DIFF for ex in examples])

    client = anthropic.Anthropic(max_retries=8)  # credentials: ANTHROPIC_API_KEY or `ant auth login`
    args.thinking_config = no_thinking_config(client, args.model)
    args.default_thinking = not args.thinking_config
    if args.default_thinking and not args.allow_thinking:
        sys.exit(f"{args.model} thinks before answering by default, and 10 answer tokens are used up by the "
                 "thinking (empty replies). Rerun with --allow_thinking (more tokens, more cost) or use another model.")
    conversations = [build_messages(ex, shots, args) for ex in examples]
    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:  # map keeps the order of the examples
        outputs = list(tqdm(pool.map(lambda m: ask_claude(client, m, args), conversations), total=len(conversations)))
    replies, stop_reasons, thought = zip(*outputs)
    seconds = time.time() - start

    preds = [parse_answer(r) for r in replies]
    correct = np.array([p == t for p, t in zip(preds, target)])  # no answer counts as wrong
    results = {f"{args.split}/acc": correct.mean(),
               f"{args.split}/acc_test_like": correct[test_like].mean(),
               f"{args.split}/no_answer": np.mean([p is None for p in preds]),
               f"{args.split}/pred_h1_share": np.mean([p == 0 for p in preds]),
               f"{args.split}/thought_share": np.mean(thought),
               "sec_per_example": seconds / len(examples)}
    table = pd.DataFrame({
        "idx": [ex["idx"] for ex in examples],
        "observation_1": [ex["observation_1"] for ex in examples],
        "observation_2": [ex["observation_2"] for ex in examples],
        "hypothesis_1": [ex["hypothesis_1"] for ex in examples],
        "hypothesis_2": [ex["hypothesis_2"] for ex in examples],
        "label": [ex["label"] for ex in examples],
        "pred": [p + 1 if p is not None else None for p in preds],
        "correct": correct,
        "p_h1": np.nan,  # not available through the API
        "test_like": test_like,
        "reply": replies,
        "stop_reason": stop_reasons,  # max_tokens: cut off before the answer was complete
        "thought": thought,  # the model thought before answering
    })

    name = run_name(args)
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, group="claude", name=name,
                     tags=["claude", *args.tags], config=vars(args) | {"n_examples": len(examples)})
    run.summary.update(results)
    run.log({f"{args.split}/predictions": wandb.Table(dataframe=table),
             f"{args.split}/confusion_matrix": wandb.plot.confusion_matrix(
                 y_true=[t for t, p in zip(target.tolist(), preds) if p is not None],
                 preds=[p for p in preds if p is not None], class_names=["h1", "h2"])})
    run.finish()

    for k, v in results.items():
        print(f"{k}: {v:.3f}")
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"{name}_{args.split}.csv", index=False)


if __name__ == "__main__":
    main()
