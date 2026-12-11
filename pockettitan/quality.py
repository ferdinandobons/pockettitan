"""Quality evaluation shared by every configuration (exact engine, lossy variants, references).

perplexity(): WikiText-2 raw test, same protocol as llama.cpp's llama-perplexity:
  non-overlapping chunks of `ctx` tokens, NLL averaged over the second half of each chunk.
mmlu(): 0-shot MMLU, answer = argmax over the logits of " A"/" B"/" C"/" D" after "Answer:".
  Questions are batched (right padding + causal mask is exact for the last real position),
  because one forward pass of an SSD-streamed MoE costs about the same for 1 or 32 sequences.
"""
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "models" / "data"


def head(model, h):
    """Apply the LM head to selected hidden states only (full-vocab logits for every position
    of a long batch would cost >1 GB of RAM)."""
    if getattr(model, "args", None) is not None and model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def wikitext_ids(tokenizer):
    df = pd.read_parquet(next((DATA / "wikitext").rglob("test-*.parquet")))
    text = "\n".join(df["text"])  # same as llama.cpp's wiki.test.raw concatenation
    return tokenizer.encode(text)


def perplexity(model, tokenizer, n_chunks=16, ctx=512, log=print):
    ids = wikitext_ids(tokenizer)
    nll, count, t0 = 0.0, 0, time.perf_counter()
    for c in range(n_chunks):
        x = mx.array(ids[c * ctx:(c + 1) * ctx])[None]
        h = model.model(x)[0, ctx // 2 - 1:-1]          # positions whose next token is scored
        logits = head(model, h).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = x[0, ctx // 2:]
        half = mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        nll -= half.sum().item()
        count += half.size
        log(f"  chunk {c+1}/{n_chunks} ppl={math.exp(nll / count):.4f} ({time.perf_counter()-t0:.0f}s)")
    return math.exp(nll / count), count


def mmlu_items(n, seed=0):
    df = pd.read_parquet(next((DATA / "mmlu").rglob("test-*.parquet")))
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def mmlu_prompt(row):
    subj = row["subject"].replace("_", " ")
    q = f"The following is a multiple choice question about {subj}.\n\n{row['question']}\n"
    for letter, choice in zip("ABCD", row["choices"]):
        q += f"{letter}. {choice}\n"
    return q + "Answer:"


def mmlu(model, tokenizer, n=256, batch=32, log=print):
    df = mmlu_items(n)
    letter_ids = [tokenizer.encode(" " + l)[-1] for l in "ABCD"]
    correct, t0 = 0, time.perf_counter()
    for b in range(0, n, batch):
        rows = df.iloc[b:b + batch]
        seqs = [tokenizer.encode(mmlu_prompt(r)) for _, r in rows.iterrows()]
        T = max(map(len, seqs))
        pad = tokenizer.pad_token_id or 0
        x = mx.array([s + [pad] * (T - len(s)) for s in seqs])
        last = mx.array([len(s) - 1 for s in seqs])
        h = model.model(x)[mx.arange(len(seqs)), last]
        sel = head(model, h)[:, letter_ids]
        pred = np.array(sel.argmax(-1))
        correct += int((pred == rows["answer"].to_numpy()).sum())
        log(f"  mmlu {b+len(seqs)}/{n} acc={correct/(b+len(seqs)):.4f} ({time.perf_counter()-t0:.0f}s)")
    return correct / n
