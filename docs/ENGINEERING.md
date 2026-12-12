# How PocketTitan is built

PocketTitan is not a general engine with a small-memory mode. It is built around one machine, an 8 GB Apple Silicon
Mac, and one model, Qwen4-35B. Every part was measured on that Mac first, then designed to fit what the hardware can do.

## Long-document tests

On 12 December 2026 we tested two documents on one MacBook Air M2 with 8 GB, the internal SSD and Codex open. Each document ran in four fresh processes in the order ordinary, optimized, optimized, ordinary. The table shows the mean of each pair. The model was loaded before timing began. The first token ends the reading phase.

| Document | Time to first token | Peak process memory while reading | Time through 256 tokens |
|---|---:|---:|---:|
| Code, 14,045 tokens | 401 → 269 s | 4.94 → 4.52 GiB | 473 → 340 s |
| Italian report, 14,053 tokens | 402 → 267 s | 5.09 → 4.42 GiB | 469 → 332 s |

**What changed.** The experimental path computes several rows and input vectors together in Metal across five IQ formats. Before the first large block, it reduces the expert cache from 1,500 to 750 MB, keeping first-layer experts available. It restores the normal limit after processing each large block. Evicted experts are read again when needed. This combines established ideas in a configuration measured on a small unified-memory Mac.

**What stayed the same.** Each document produced the same 256 greedy choices and identical raw scores at every step across all four runs. The test continued past an end token if necessary. This checks numerical agreement on those inputs. It does not evaluate factual accuracy.

**Where the benefit stops.** On Italian prose, peak memory during the subsequent answer rose by about 30 MiB. System-wide pages moved to disk over the entire run fell by 80–82%. That counter includes other applications and excludes ordinary model reads. The weight files and their disk footprint stayed the same.

**Follow-up questions.** In six separate two-turn sessions on code, all configurations reused 14,299 processed tokens. The next answer began in 3.51 s with ordinary settings and 3.40 s with the full experiment. Replacing the earlier question or editing a document can invalidate part of this state. Those cases may take much longer.

**Experimental automatic selection.** Set `PT_AUTO_LONG=1` for the tested M2 Air with 8 GB and Qwen4 GSQ IQ3_XXS. It checks the hardware, tensor layout and calculations before accelerating fresh prompts of at least 14,000 tokens with 4,096-token chunks, a 16,384-token context and a 1.5 GB expert cache. Disk prefix boundaries, reused prompts and manual tuning can prevent activation. Leave the variable unset for standard operation.

Across eight two-turn sessions (two series in opposite order, four runs per configuration), mean time to the first token fell from 390 to 269 seconds. The first request peaked at 4.50 GiB versus 4.95 GiB on average. All 384 token choices and scores matched in each session. The next answer began in 3.39 seconds versus 3.25 seconds, with a 55 MiB higher average peak. On one automatic follow-up macOS swapped out 4,952 pages, compared with zero in all four controls. This system-wide counter includes other applications. The feature remains opt-in.


## 1. We measured the Mac before we built for it

| What we measured on a MacBook Air M2 with 8 GB | Result | What we did with it |
|---|---|---|
| SSD speed by read size | about 1.5 GB/s for 256 KB random reads; small reads are much slower | reads are aligned to 16 KB (the Mac's page size) and sized so each model part is one read |
| Time for the GPU to compute one token with everything in memory | 80 ms | this is the floor; everything else is overhead we work to remove |
| Cost of each stop where the computer checks what the GPU chose | about 1.9 ms, 40 times per token | the biggest overhead today, and the main target of our current work |
| Memory macOS really leaves to an app on an 8 GB Mac | a cache of 1.5 GB works best; 1.9 GB is slower because macOS starts to swap | the cache size is set by measurement, not by how much memory looks free |
| Memory pressure and swap | measured in every run, next to a run with the engine stopped | a setting is kept only if swap is not worse |

## 2. What is inside

**Reading from the SSD**
- The large model parts are read directly, bypassing the system file cache, so they do not fill your memory twice.
- A pool of reader threads with an urgent queue: parts the model needs right now go first, early reads wait.
- Every part of the model is read with one request, at its exact size. The model file has about 12 different part sizes,
  and each gets a buffer of its own size, so no memory is wasted on padding.

**Keeping the right parts in memory**
- A cache that keeps the parts used most, with a slow decay so old habits fade. The decay rate was chosen by A/B test:
  it reads 7 % less data than the next best value.
- Memory is counted in bytes, with a hard limit. Spare buffers are kept in a small pool with a fixed size, so the
  engine's memory does not creep up over a long run.
- The cache starts filled, spread evenly over the model, so the first answer does not start cold.

**Reading early**
- While the model computes one step, PocketTitan predicts what the next step will need and starts reading it.
- The prediction uses the model's own internal mixing for the next step, not a rough guess. This cut the data read per
  token from 372 MB to 301 MB in our tests, before the other improvements.

**Reading the model file exactly**
- Everything comes from the one published file: the large compressed parts and the small parts used for every word.
  The small parts are repacked bit for bit into formats the Mac's GPU reads fast, and checked against the reference
  reader (811 checks).
- Some parts are stored in the file in an order that differs from the Mac engine's; they are reordered on load, exactly.

**Computing on the published file**
- The model file is used exactly as ISTA-DASLab published it. Custom Metal GPU kernels compute directly on its compressed
  blocks. Nothing is converted or re-compressed, so there is no extra quality loss.
- Large tables that are used rarely (word embeddings and a 21 GB lookup table) stay on the SSD. Only the rows a token
  needs are read.
- Long prompts are read in large chunks: 700 tokens went from 101 s to 19 s.
- Long conversations (beyond 2,000 tokens) use the model's own attention selector, checked against a reference.

**Chat, server and memory for long conversations**
- A light tokenizer that loads without the full transformers stack: about 60 MB less memory.
- Conversation state is kept between turns, so each turn reads only the new text. For long first messages the state is
  also saved on the SSD and reused by later sessions.
- Optional 8-bit memory for long conversations: at 8,000 tokens it takes 0.43 GB instead of 0.8 GB, at a measured
  quality cost of +0.05 % perplexity. (Our benchmark numbers use full precision.)
- OpenAI- and Anthropic-compatible server with streaming and tool calling in both of Qwen's formats.
- A live dashboard that costs the engine about 2 ms per second.

## 3. How we check every change

- **Same answers, to the bit.** A change that should not affect the answers must give identical output: same text,
  same probabilities. Our main test: 1,000 questions, all identical, whatever the cache size.
- **Quality against a reference engine.** We compare with llama.cpp running the same file: perplexity on a standard text,
  and 1,000 multiple-choice questions.
- **Long runs, alternated.** Every speed number comes from runs of at least 10 minutes, in the order A, B, A, B, so heat
  and background activity affect both sides equally.
- **Rules written before the test.** Each change has a pass mark set before we run it. If it misses, it is not adopted,
  even when it looks close. Most ideas we test do not pass.
- **Independent review.** Every change to the engine is reviewed by a second AI model before it is measured.

**Methods we use to measure**
- Quality is measured while the engine really runs: the text is fed one token at a time through the real cache and the
  real early reading, not through a shortcut.
- Paired comparisons: the same texts and questions on both sides, with confidence intervals.
- A safety watchdog stops a test if macOS starts swapping heavily, so no result comes from a Mac in trouble.
- Simulators replay recorded runs to test cache ideas in minutes; they are checked against real runs before we trust them.

## 4. Also in this repository: the research engine for NVIDIA PCs

Our lab runs on a Windows PC with an NVIDIA RTX 4060 (8 GB) and a slow SATA SSD. It is not a supported platform, but its
engine is in the repository and has its own optimizations: three memory tiers (GPU, RAM, SSD), the whole token run as
CUDA graphs, tuned GPU kernels (all matrix work of one token from 57 ms to 18 ms), a CPU path for experts kept in RAM,
and "runahead", which keeps computing while the SSD is busy.

## Optional faster modes

Exact is the default, and Qwen4-35B runs only in exact mode. For the older Qwen3 models in the MLX format, optional
modes trade a little quality for speed. They are off unless you ask for them, and their cost is measured (the Qwen4 figures
below come from our tests on its MLX 4-bit version):

| Option | What it does | Measured cost |
|---|---|---|
| `--quality balanced` | when a part that matters little is not in memory, it is skipped instead of read; the rest is rebalanced | Qwen4-35B: 77.3 % → 76.5 % on a 1,000-question test; Qwen3-Next-80B: perplexity +2.5 % |
| `--quality fast` | skips more, and can use a similar part already in memory in place of a missing one | quality falls fast as skipping grows: 69.9 % and then 30.9 % on the same test |
| 3-bit reads (older MLX 4-bit models only) | parts that matter little are read at 3 bits instead of 4, 25 % fewer bytes, and upgraded when they matter | perplexity within noise on Qwen3-30B (-0.14 %) |

## 5. What we do not claim

- The techniques are known ones. What we add is the tuning to one machine and the measurement behind each choice.
- Mac figures come from one MacBook Air M2 with 8 GB. The llama.cpp reference ran on a PC. These results compare answer quality across engines. They cannot establish a relative speed advantage.

## Standalone agent design

The CLI loads the existing inference session once. Interactive Qwen4 GSQ uses a compact tool instruction with a 120-token shared prefix at low reasoning effort. It loads no separate classifier. Use `--offline` to omit the tools. Tool data is capped at 768 tokens per result. Automatic page access is limited to URLs supplied by the user or recorded from structured search results. The client checks the DNS answers on every hop and connects directly to a checked address with TLS hostname verification. Approving a local read blocks network tools until a new chat.

The design draws on [DwarfStar's in-process agent](https://github.com/antirez/ds4#native-coding-agent), [Colibri's API and tool support](https://github.com/JustVugg/colibri/blob/main/docs/api.md#tool-calling-support) and [Strata's agent permissions](https://github.com/Niko1221/Strata/blob/main/docs/SAFETY.md). PocketTitan keeps terminal execution separate from HTTP tool-call parsing. The local path requires complete native tool delimiters, a normal stop and per-operation approval for local files. The service returns calls to external clients for them to execute.

## Language coverage

Use English prose as the primary language benchmark, with code, Italian and other languages as separate checks. Code throughput cannot establish natural-language quality. Keep inference settings identical across languages. Tokenizer round trips verify the input path only. Answer correctness and speed require separate model runs.
