# How PocketTitan is built

PocketTitan is not a general engine with a small-memory mode. It is built around one machine, an 8 GB Apple Silicon
Mac, and one model, Qwen4-35B. Every part was measured on that Mac first, then designed to fit what the hardware can do.

This page lists what is inside and how we check it.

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
- The model file is used exactly as IST-DASLab published it. Custom Metal GPU kernels compute directly on its compressed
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
- All numbers are from one MacBook Air M2 with 8 GB. Other Macs may differ.
