import argparse
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests
import wandb
from tqdm import tqdm

from src.data import load_ds

WANDB_ENTITY = "mara-eckart-nlp"
WANDB_PROJECT = "art-p2"
RESULTS_DIR = ROOT / "project2" / "results"
DEFAULT_MODEL = "qwen3.5:9b-q8_0"
OLLAMA_URL = "http://localhost:11434/api/chat"
TOP_LOGPROBS = 10  # candidates per generated token
TEST_LIKE_MIN_DIFF = 5  # same subset as in evaluate_ablation.py

SYSTEM = {
    "basic": ("You are given the beginning and the end of a short story. "
              "Decide which of two hypotheses better explains what happened in between."),
    "structured": ("#Background#\n"
                   "Abductive reasoning: you see the beginning and the end of a short everyday story "
                   "and infer what most plausibly happened in between."),
}
SYSTEM_H_ONLY = "You are given two hypotheses about an event in a short everyday story. The story itself is not shown."
ANSWER_FORMAT = {
    "plain": "Reply only with 'Answer: 1' or 'Answer: 2'.",
    "cot": "First explain your reasoning in a few sentences, then end with 'Answer: 1' or 'Answer: 2'.",
    "thinking": "Think it through, then end with 'Answer: 1' or 'Answer: 2'.",
}
STEPS = {  # structured template
    "story": ("1. Read the beginning and the end of the story.\n"
              "2. For each hypothesis, check whether beginning -> hypothesis -> end forms a coherent story.\n"
              "3. Choose the hypothesis that best explains how the story gets to its end."),
    "h_only": ("1. Read both hypotheses.\n"
               "2. Choose the one that is the more plausible event in an everyday story."),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    p.add_argument("--template", default="basic", choices=["basic", "structured"],
                   help="structured: sections, separators and task steps")
    p.add_argument("--prompt", default="zero_shot", choices=["zero_shot", "few_shot"])
    p.add_argument("--n_shots", type=int, default=4, help="few_shot: examples from train, half with answer 1, half with 2")
    reasoning = p.add_mutually_exclusive_group()
    reasoning.add_argument("--cot", action="store_true", help="prompted chain of thought: reasoning written in the answer")
    reasoning.add_argument("--thinking", action="store_true", help="Qwen thinking mode: built-in reasoning before the answer")
    p.add_argument("--variant", default="original", choices=["original", "shuffled_obs", "h_only"],
                   help="shuffled_obs: observations of another story; h_only: hypotheses without the story")
    p.add_argument("--swap", action="store_true", help="also ask with h1/h2 swapped: is the answer order-invariant?")
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--sample", type=int, default=None, help="random subset of N examples (same for every run)")
    p.add_argument("--limit", type=int, default=None, help="only the first N examples (quick check)")
    p.add_argument("--max_model_len", type=int, default=12288, help="context length (ollama: num_ctx)")
    p.add_argument("--workers", type=int, default=4, help="ollama: parallel requests (set OLLAMA_NUM_PARALLEL as well)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed of the model")
    p.add_argument("--tags", nargs="*", default=[])
    args = p.parse_args()
    args.reasoning = "thinking" if args.thinking else "cot" if args.cot else "plain"
    return args


def n_diff_words(h1: str, h2: str) -> int:
    w1, w2 = set(re.findall(r"\w+", h1.lower())), set(re.findall(r"\w+", h2.lower()))
    return len(w1 ^ w2)


def select_examples(split_ds, args) -> list[dict]:
    examples = [dict(ex) | {"idx": i} for i, ex in enumerate(split_ds)]  # idx: join with other models' predictions
    if args.sample:  # fixed seed 0
        examples = sorted(random.Random(0).sample(examples, args.sample), key=lambda ex: ex["idx"])
    return examples[: args.limit]


def make_variant(examples: list[dict], variant: str) -> list[dict]:
    if variant == "shuffled_obs":  # observations of a different story
        n = len(examples)
        return [ex | {"observation_1": examples[(i + n // 2) % n]["observation_1"],
                      "observation_2": examples[(i + n // 2) % n]["observation_2"]} for i, ex in enumerate(examples)]
    return examples  # h_only: the story is left out


def question(ex: dict, args) -> str:
    h_only = args.variant == "h_only"
    if args.template == "basic":
        story = "" if h_only else (f"Observation 1 (beginning): {ex['observation_1']}\n"
                                   f"Observation 2 (end): {ex['observation_2']}\n\n")
        ask = "Which hypothesis is more plausible? " if h_only else "Which hypothesis is the more likely explanation? "
        return (story + f"Hypothesis 1: {ex['hypothesis_1']}\nHypothesis 2: {ex['hypothesis_2']}\n\n"
                + ask + ANSWER_FORMAT[args.reasoning])
    story = "" if h_only else (f"#Story#\n===\nObservation 1 (beginning): {ex['observation_1']}\n"
                               f"Observation 2 (end): {ex['observation_2']}\n===\n\n")
    return (story + f"#Hypotheses#\n===\nHypothesis 1: {ex['hypothesis_1']}\nHypothesis 2: {ex['hypothesis_2']}\n===\n\n"
            f"#Task steps#\n{STEPS['h_only' if h_only else 'story']}\n\n#Output#\n{ANSWER_FORMAT[args.reasoning]}")


def pick_shots(train, n_shots: int) -> list[dict]:
    """fixed few-shot examples (seed 0), balanced labels, so the prompt doesn't favour one answer"""
    rng = random.Random(0)
    shots = []
    for target in (0, 1):
        idx = [i for i, t in enumerate(train["target"]) if t == target]
        shots += [train[i] for i in rng.sample(idx, n_shots // 2)]
    rng.shuffle(shots)
    return shots


def build_messages(ex: dict, shots: list[dict], args) -> list[dict]:
    system = SYSTEM_H_ONLY if args.variant == "h_only" else SYSTEM[args.template]
    messages = [{"role": "system", "content": system}]
    for shot in shots:  # earlier turns of the conversation, answered correctly (answer only, no reasoning)
        messages += [{"role": "user", "content": question(shot, args)},
                     {"role": "assistant", "content": f"Answer: {shot['label']}"}]
    return messages + [{"role": "user", "content": question(ex, args)}]


def parse_answer(text: str) -> int | None:
    """0/1 like target, None if the reply has no answer"""
    text = text.split("</think>")[-1]  # only what comes after the reasoning
    found = re.findall(r"Answer:\s*\**\s*([12])", text)
    if not found and text.strip() in {"1", "2"}:
        found = [text.strip()]
    return int(found[-1]) - 1 if found else None


def answer_prob(tokens: list[tuple[str, dict[str, float]]]) -> float | None:
    for i in range(len(tokens) - 1, -1, -1):
        before = "".join(t for t, _ in tokens[max(0, i - 4):i]).replace("*", "").rstrip()
        if tokens[i][0].strip() in {"1", "2"} and before.endswith("Answer:"):
            top = tokens[i][1]
            lp = {d: max([v for c, v in top.items() if c.strip() == d], default=-np.inf) for d in ("1", "2")}
            if np.isinf(lp["1"]) and np.isinf(lp["2"]):
                return None
            return float(1 / (1 + np.exp(lp["2"] - lp["1"])))  # renormalized over the two answers
    return None


def sampling(args) -> dict:
    if args.reasoning == "thinking":  # thinking mode for general tasks
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5, "max_tokens": 8000}
    if args.reasoning == "cot":  
        return {"temperature": 0.0, "max_tokens": 1024}
    return {"temperature": 0.0, "max_tokens": 10}  # greedy: deterministic answer


def ask_ollama(messages: list[dict], args) -> tuple[str, float | None]:
    s = sampling(args)
    options = {k: v for k, v in s.items() if k != "max_tokens"} | {
        "num_predict": s["max_tokens"], "num_ctx": args.max_model_len, "seed": args.seed}
    r = requests.post(OLLAMA_URL, timeout=900, json={
        "model": args.model, "messages": messages, "think": args.thinking, "stream": False, "options": options,
        "logprobs": True, "top_logprobs": TOP_LOGPROBS})
    r.raise_for_status()
    message = r.json()["message"]
    thinking = message.get("thinking") or ""  # ollama returns the reasoning separately
    text = f"<think>{thinking}</think>{message['content']}" if thinking else message["content"]
    tokens = [(t["token"], {c["token"]: c["logprob"] for c in t.get("top_logprobs", [])})
              for t in r.json().get("logprobs") or []]
    return text, answer_prob(tokens)


def generate(examples: list[dict], shots: list[dict], args) -> list[tuple[str, float | None]]:
    """(reply, P(h1)) per example"""
    conversations = [build_messages(ex, shots, args) for ex in examples]
    with ThreadPoolExecutor(args.workers) as pool:  # map keeps the order of the examples
        return list(tqdm(pool.map(lambda m: ask_ollama(m, args), conversations), total=len(conversations)))


def run_name(args) -> str:
    parts = [f"llm-{args.model.split('/')[-1].replace(':', '-')}", args.template, args.prompt]
    parts += [x for x in [args.reasoning if args.reasoning != "plain" else "",
                          args.variant if args.variant != "original" else "",
                          f"n{args.sample}" if args.sample else ""] if x]
    return "_".join(parts + [f"s{args.seed}", *args.tags])


def main():
    args = parse_args()
    ds = load_ds()
    examples = make_variant(select_examples(ds[args.split], args), args.variant)
    shots = pick_shots(ds["train"], args.n_shots) if args.prompt == "few_shot" else []
    target = np.array([ex["target"] for ex in examples])
    test_like = np.array([n_diff_words(ex["hypothesis_1"], ex["hypothesis_2"]) > TEST_LIKE_MIN_DIFF for ex in examples])

    start = time.time()
    replies, p_h1 = zip(*generate(examples, shots, args))
    seconds = time.time() - start
    preds = [parse_answer(r) for r in replies]
    correct = np.array([p == t for p, t in zip(preds, target)])  # no answer counts as wrong
    results = {f"{args.split}/acc": correct.mean(),
               f"{args.split}/acc_test_like": correct[test_like].mean(),
               f"{args.split}/no_answer": np.mean([p is None for p in preds]),
               f"{args.split}/pred_h1_share": np.mean([p == 0 for p in preds]),  # position bias: label share is ca. 0.5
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
        "p_h1": p_h1,  # model's probability for h1 at the answer token 
        "p_h2": [1 - p if p is not None else None for p in p_h1],  
        "test_like": test_like,
        "reply": replies,
    })

    if args.swap:  # same question with h1/h2 swapped
        swapped = [ex | {"hypothesis_1": ex["hypothesis_2"], "hypothesis_2": ex["hypothesis_1"]} for ex in examples]
        swap_replies, swap_p_h1 = zip(*generate(swapped, shots, args))
        swap_preds = [parse_answer(r) for r in swap_replies]
        results[f"{args.split}/acc_swap"] = np.mean([p is not None and 1 - p == t for p, t in zip(swap_preds, target)])
        results[f"{args.split}/swap_flip_rate"] = np.mean([p is not None and q is not None and p != q
                                                           for p, q in zip(preds, swap_preds)])
        table["pred_swap"] = [2 - q if q is not None else None for q in swap_preds]  # mapped back to original order
        table["p_h1_swap"] = [1 - q if q is not None else None for q in swap_p_h1]  # p(original h1), asked in swapped order

    name = run_name(args)
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, group="llm", name=name,
                     tags=["llm", *args.tags], config=vars(args) | {"n_examples": len(examples)})
    run.summary.update(results)
    run.log({f"{args.split}/predictions": wandb.Table(dataframe=table),
             # only examples with an answer 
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
