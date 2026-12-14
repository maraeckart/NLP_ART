# NLP_ART

HSLU NLP HS26 course project: **Abductive Commonsense Reasoning (ART)**.
Given two observations O1 and O2, choose the more plausible of two hypotheses.

- Dataset: [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)
- Project 1: word embeddings (word2vec) and word embeddings + RNN
- Project 2: Transformers (randomly initialized, pretrained, LLM)
- Experiment tracking: [W&B view "Project 1 – final results"](https://wandb.ai/mara-eckart-nlp/art-p1?nw=nn8kaxbqkgu)
- Experiment tracking project 2: [W&B view "Project 2 – Transformers"](https://wandb.ai/mara-eckart-nlp/art-p2?nw=fj4f746o9rv), [W&B view "Project 2 – LLM"](https://wandb.ai/mara-eckart-nlp/art-p2?nw=vai19o8d8d5)
- Author: Mara Eckart (HSLU, NLP HS26)


## Dataset

ART, course version `amarfurt/art-nlp-hs26`: two observations O1, O2 and two hypotheses h1, h2, label = the more plausible hypothesis.
Train 16,801 / validation 1,000 / test 1,532. 
## Repository structure

```
NLP_ART/
├── src/                 # shared code: preprocessing, datamodule, classifier, prediction tables
├── project1/
│   ├── word2vec.py      # word2vec + 2-layer ReLU classifier
│   ├── RNN.py           # word2vec + 2-layer LSTM/GRU + 2-layer ReLU classifier
│   ├── find_batch_size.py
│   ├── sweeps/          # W&B sweep configs
│   └── notebooks/       # data exploration, preprocessing check
├── project2/
│   ├── finetune.py      # RoBERTa-base (random or pretrained init), training + --test_only
│   ├── models.py        # cross-encoder / bi-encoder with 2-layer ReLU classifier
│   ├── preprocessing.py # input formats, tokenization, batching
│   ├── evaluate_ablation.py  # no / shuffled observations, swapped hypotheses
│   ├── explain_saliency.py   # gradient x input attributions
│   ├── llm_prompting.py      # Qwen3.5-9B via Ollama: prompt variants, answer probabilities
│   ├── claude_prompting.py   # same prompts with Claude (Anthropic API), comparison only
│   ├── find_batch_size.py
│   ├── sweeps/          # W&B sweep configs (lr, weight decay, dropout, seeds)
│   ├── notebooks/       # confusion matrices, test-like subset, XAI, LLM error analysis
│   └── results/         # per-example predictions (ablations, saliency, LLM) 
├── tests/               # unit tests 
├── data/                # downloaded embeddings/caches 
├── checkpoints/         # model checkpoints 
├── EXPECTATIONS.md      # expected test scores
└── requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate 
pip install -r requirements.txt                    
wandb login
python -m pytest                                  
```

LLM part: install [Ollama](https://ollama.com), then `ollama pull qwen3.5:9b-q8_0` and keep `ollama serve` running.
Claude comparison (optional, billed API): `ant auth login` or `ANTHROPIC_API_KEY`.

## Project 1

### Commands

```bash
python project1/word2vec.py --lr 0.001 --hidden_dim 512 --dropout 0.2 --patience 6 --seed 42 --test
python project1/RNN.py --input_format h_last --lr 0.01 --hidden_dim 128 --dropout 0.5 --batch_size 512 --seed 42 --test
```
Add `--accelerator gpu --num_workers 4` on GPUHub

### Preprocessing Decisions (project 1)

- **Format cleaning:** no HTML in the data, but some curly apostrophes, broken characters, line breaks and double spaces → normalized; missing apostrophes restored (didnt → didn't, keeps negation); digits → `#` (`10` → `##`).
- **Tokenization:** NLTK `word_tokenize`, splits punctuation from words (`word.` → `word`, `.`).
- **No lowercasing:** Google News word2vec is cased, and capitalization carries information (names).
- **No stemming/lemmatization:** the pretrained vocabulary contains full word forms, stems often don't exist in it.
- **No stopword removal:** small words like *never*/*not* can be the only difference between h1 and h2.
- **Punctuation removed:** almost every sentence ends with `.`, so it carries no signal and has few word2vec vectors (optional flag for the RNN).
- **Unknown words:** mapped to `<unk>` and ignored when averaging. GoogleNews lacks lowercase *to/a/and/of* but has *To/A/And/Of*, so lookup tries exact → lowercase → Capitalized (train `<unk>` rate 11.6% → 1.0%; remaining: *'s*, names, typos, rare words).
- **No truncation:** sentences are short (median 8 words, max 30).
- **Labels:** {1, 2} mapped to class indices {0, 1} (`target`), cross-entropy over the two scores.
- **Splits:** given train/validation/test splits; tuning on validation only, test once at the end. 6 train rows with an empty hypothesis (`{}.`/`.`) removed.
- **Vocabulary/embedding:** built from train only (words with a word2vec vector + `<pad>`, `<unk>`, `<sep>`), pretrained word2vec-google-news-300.
- **Batching/padding:** pad to the longest sentence per batch with `<pad>`

### Results

| model | seeds | val acc | test acc |
|---|---|---|---|
| word2vec + MLP | 42 | 0.711 | 0.524 |
| LSTM (h_last) | 42, 43, 44 | 0.704 ± 0.018 | 0.544 ± 0.007 |
| LSTM h_only | 42 | 0.697 | 0.522 |

- Hyperparameters chosen on validation only, test evaluated once per seed (best val/acc checkpoint)
- The LSTM is slightly better than h_only → it mostly uses the hypothesis, not the observations

## Project 2

### Commands

```bash
# RoBERTa-base, final configurations; 
python project2/finetune.py --init random --accelerator gpu --precision bf16-mixed --num_workers 4
python project2/finetune.py --init pretrained --accelerator gpu --precision bf16-mixed --num_workers 4
python project2/finetune.py --init pretrained --architecture bi --accelerator gpu --precision bf16-mixed --num_workers 4

# test a trained checkpoint, ablations, saliency
python project2/finetune.py --init pretrained --test_only RUN_ID --accelerator gpu --precision bf16-mixed
python project2/evaluate_ablation.py --init pretrained --run_id RUN_ID
python project2/explain_saliency.py --init pretrained --run_id RUN_ID --split test

# LLM (Mac/Ollama): prompt variants on validation, final configuration (few-shot) on test
python project2/llm_prompting.py --prompt few_shot --split test
python project2/llm_prompting.py --prompt few_shot --thinking --sample 200
python project2/claude_prompting.py --split test
```

### Results

Accuracy, mean ± std over seeds 42, 43, 44 (bi-encoder: seed 42 only). Model selection on validation, test evaluated once per run.

| model | val acc | test acc |
|---|---|---|
| project 1: LSTM (h_last) | 0.704 ± 0.018 | 0.544 ± 0.007 |
| RoBERTa random init, separate | 0.664 ± 0.008 | 0.544 ± 0.008 |
| RoBERTa random init, h_only | 0.683 ± 0.010 | 0.537 ± 0.008 |
| RoBERTa pretrained, separate (cross-encoder) | 0.895 ± 0.004 | 0.684 ± 0.008 |
| RoBERTa pretrained, joint | 0.859 ± 0.007 | 0.617 ± 0.007 |
| RoBERTa pretrained, h_only | 0.780 ± 0.009 | 0.589 ± 0.016 |
| RoBERTa pretrained, bi-encoder | 0.820 | 0.607 |

LLM: Qwen3.5-9B (Q8_0, Ollama), greedy decoding (thinking mode: sampling with the model card settings), no training.<br>Few-shot: 4 fixed training examples (2 per label). <br>± = 95% interval over examples (greedy decoding is deterministic, so no seed variance).

| prompt | val acc | test acc |
|---|---|---|
| zero-shot | 0.933 ± 0.015 | 0.828 ± 0.019 |
| few-shot (final configuration) | 0.947 ± 0.014 | 0.836 ± 0.019 |
| zero-shot chain of thought | 0.933 ± 0.015 | 0.824 ± 0.019 |
| few-shot structured template | 0.943 ± 0.014 | 0.833 ± 0.019 |
| few-shot thinking mode (200 examples) | 0.970 ± 0.024 | 0.865 ± 0.047 |
| Claude Sonnet 5.5, few-shot (200 examples) | 0.970 ± 0.024 | 0.885 ± 0.044 |


### Decisions

- **Preprocessing:** same `clean_text` as project 1, RoBERTa's own BPE tokenizer; no lowercasing, stopword removal or truncation → the model was pretrained on raw cased text, and all inputs fit in 512 tokens.
- **Input format:** `separate` = `<s> O1 h O2 </s>` per hypothesis, same scorer for both, softmax over the two scores → no position bias. `joint`, `h_only` and a bi-encoder for comparison.
- **Model:** `roberta-base` with the same configuration for both inits → only the starting weights differ; 2-layer MLP classifier on the `<s>` vector as in project 1.
- **Training:** AdamW with warmup and linear decay, dropout 0.3, weight decay 0.1, batch size 128; learning rate 3e-5 (random) / 1e-5 (pretrained) → chosen in sweeps on validation.
- **Model selection:** early stopping on val loss, best val accuracy checkpoint; test once per run, 3 seeds.
- **LLM:** Qwen3.5-9B (8-bit) on Ollama → runs locally on the Mac; greedy decoding, answer parsed as `Answer: 1/2`, confidence from the answer-token probabilities.
- **Few-shot:** 4 fixed training examples, 2 per label → same prompt in every run, no label bias.



## References

- Bhagavatula et al. (2020). Abductive Commonsense Reasoning. ICLR. https://arxiv.org/abs/1908.05739
- Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. https://arxiv.org/abs/1907.11692
- Reimers & Gurevych (2019). Sentence-BERT. https://arxiv.org/abs/1908.10084
- Simonyan et al. (2014), Shrikumar et al. (2017): gradient (x input) saliency. https://arxiv.org/abs/1312.6034, https://arxiv.org/abs/1704.02685
- Qwen3.5-9B model card (recommended sampling settings for thinking mode). https://huggingface.co/Qwen/Qwen3.5-9B
- Alibaba Cloud Model Studio, prompt engineering guide (structured template). https://www.alibabacloud.com/help/en/model-studio/prompt-engineering-guide

## Use of AI tools

Claude Code was used as a coding assistant, mainly for the LLM, XAI and ablation scripts, the tests and the analysis notebooks. I set up the training pipeline, designed the experiments, chose the configurations and ran and evaluated all runs; generated code was reviewed and tested by me.

## License

MIT, see [LICENSE](LICENSE).
