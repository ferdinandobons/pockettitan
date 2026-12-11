<p align="center"><img src="docs/brand/logo2d_1_lockup.png" alt="PocketTitan" width="440"></p>

<h3 align="center">Big AI models on an 8 GB Mac.<br>No skipped experts, no extra quantization, no shortcuts.</h3>

<p align="center">
Qwen4-35B is a 15.5 GB model. PocketTitan runs it on an 8 GB MacBook Air, offline, free and open source (MIT).<br>
Our goal: big models on the Macs people already own. Qwen4-35B is the first.
</p>

<p align="center">
<a href="#quick-start"><b>Quick start</b></a> · <a href="#no-shortcuts">No shortcuts</a> · <a href="#why-not-just-a-small-model">Why not a small model?</a> · <a href="#fast-or-exact-every-engine-chooses">Fast or exact</a> · <a href="#use-it-from-apps">Use it from apps</a> · <a href="#results-in-detail">Results</a> · <a href="#how-it-works">How it works</a> · <a href="#faq">FAQ</a>
</p>

| 15.5 GB | 8 GB | about 4 GB | 5.3 tokens/s | 79.4 % MMLU |
|:---:|:---:|:---:|:---:|:---:|
| the model file | the Mac (MacBook Air M2) | memory PocketTitan uses | writing speed, other apps closed | same file in llama.cpp: 80.0 % |

> **Status: experimental.** All numbers come from one MacBook Air M2 with 8 GB. Other 8 GB Apple Silicon Macs (M1, M3, M4)
> should work, but we have not tested them.

---

## No shortcuts

If you build inference engines, you know a 15.5 GB model does not fit in 8 GB. To make it fit, engines usually cut
corners. We checked each one. PocketTitan uses none of them:

| Common shortcut | PocketTitan |
|---|---|
| Skip experts, or use fewer than the model asks for (lower top-k) | every routed expert is read and computed |
| Swap a missing expert for a cached one, or guess its output | never: a missing expert is always read from the SSD |
| Re-quantize the weights smaller (2-bit, 1-bit) | the published [IST-DASLab GSQ file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) is used exactly as released (3-bit IQ3_XXS) |
| Let results change when the cache is small | 1,000 of 1,000 MMLU answers and log-probabilities identical, to the last bit, at any cache size |

**The proof:** the same file in llama.cpp, which reads it whole on a 32 GB machine, gives perplexity 7.22 and MMLU 80.0 %.
PocketTitan on the 8 GB Mac gives 7.27 and 79.4 %. The small gap is number precision inside the two engines, not skipped
work (details in [Results](#results-in-detail)).

**Where the speed comes from:** what is read, when, and how. The model's experts stay on the SSD; the ones used most stay
in a 1.5 GB cache; the next ones are read early, while the GPU works; custom Metal kernels compute directly on the
published file. Everything we built and measured: **[docs/ENGINEERING.md](docs/ENGINEERING.md)**.

## Why not just a small model?

On an 8 GB Mac the usual choice is a small model that fits in memory. It is much faster. It also knows less. Same 1,000
MMLU questions, same scoring, both in llama.cpp:

| Model | Fits in 8 GB as is? | MMLU (1,000 questions) |
|---|---|---|
| Qwen3-8B (Q4_K_M, about 5 GB) | yes | 70.6 % |
| **Qwen4-35B (GSQ IQ3_XXS, 15.5 GB), with PocketTitan** | **no, so PocketTitan streams it** | **79.4 %** (llama.cpp on the same file: 80.0 %) |

About 9 points more, in exchange for speed. Use a small model when you need fast chat. Use PocketTitan when the answer
matters more than the wait: jobs you start and come back to, coding agents working in the background, private documents
that must stay on your Mac.

## Fast or exact: every engine chooses

When a model is bigger than memory, something has to give: speed, quality, or the memory you need. There is no best
engine. Each one picks a trade-off.

| Engine | Speed | Answers | Memory needed | Pick it when |
|---|---|---|---|---|
| **PocketTitan** | 5.3 tokens/s | **exact** | **8 GB Mac** | you want the full model on a small Mac |
| smol-metal | 12.4 tokens/s ¹ | approximate: skips or replaces missing parts | 8 GB Mac | speed matters more than exact answers |
| Strata (Compact) | 6.65 tokens/s ² | approximate: a lighter model (89.3 % agreement ¹) | 8 GB PC with NVIDIA | Windows, speed first |
| llama.cpp, mlx-lm | fast | exact | most of the model in memory | the model fits in your memory |
| DwarfStar (ds4), Swiftlet | fast (about 70 tokens/s in memory ¹) | exact | 16-24 GB or more | you have a bigger Mac |

¹ the authors' own numbers, not reproduced by us. ² measured by us on a PC with 8 GiB.

Faster engines on 8 GB get their speed by running a lighter version of the model. That is a fair choice for many uses,
but it costs correct answers. We measured how much, with our own engine. For each word, the model picks 8 experts and
gives each one a weight. "Skipping" means: if an expert is not in memory and its weight is small, leave it out instead of
reading it from the SSD. The bigger the cut-off, the more is skipped and the faster it goes.

| What is skipped | Correct answers (MMLU, 1,000 questions) | Same answer as the full model |
|---|---|---|
| **nothing (PocketTitan)** | **77.3 %** | **100 %** |
| experts with weight under 7 % | 76.5 % | 92 % |
| experts with weight under 10 % | 69.9 % | 79 % |
| experts with weight under 15 % | 30.9 % | 34 % |

Measured on Qwen4-35B (MLX 4-bit version), with 15 % of the experts in memory. A little skipping costs almost nothing;
more skipping, where the real speed-up is, makes quality fall fast. PocketTitan never skips: slower, and every answer is
the one the published model would give.

## Is it for you?

| Good fit | Not a good fit |
|---|---|
| You have an 8 GB Apple Silicon Mac and want a strong model that runs fully offline | You want fast chat: a small model that fits in memory answers much faster |
| Your data must stay on your computer (contracts, client data, health data) | Your Mac has enough memory for the whole model: an in-memory engine (llama.cpp, mlx-lm, ds4) is faster |
| You can wait: 5 tokens/s is about 18,000 tokens an hour, fine for jobs you leave running | You need long prompts read fast: the prompt is read slowly |
| You want answers you can trust to be the published model's | You have a PC, or a Mac with an Intel chip: not supported |

## Quick start

You need an Apple Silicon Mac (M1 or newer), Python 3.12 or newer ([python.org](https://www.python.org/downloads/)), and
about 16 GB of free disk (only the parts of the model the engine uses are downloaded).

**The easy way: let your AI assistant do it.** Open Claude Code, Codex or Cursor in an empty folder and paste:

> Install PocketTitan from https://github.com/ferdinandobons/pockettitan on this Mac. Clone it, then read AGENTS.md
> and follow it step by step. Ask me before downloading any model, and tell me its size.

**By hand:**

1. **Install.** The script checks your Mac, installs everything in a `.venv` folder and measures your disk.

   ```
   git clone https://github.com/ferdinandobons/pockettitan && cd pockettitan
   sh scripts/install.sh
   source .venv/bin/activate
   ```

2. **Download Qwen4-35B and talk to it.** The exact download commands are in
   [docs/MAC_QUICKSTART.md](docs/MAC_QUICKSTART.md). Then:

   ```
   pockettitan chat  --model ~/models/Qwen4-35B-A3B-GSQ   # talk in the terminal
   pockettitan serve --model ~/models/Qwen4-35B-A3B-GSQ   # a server for your apps
   ```

   It sets itself up for your Mac: memory, cache and context length. Qwen4-35B always runs in exact mode.

`pockettitan doctor` shows your memory, your disk speed and the settings it will use. `pockettitan monitor` opens a live
dashboard. All settings: [docs/USAGE.md](docs/USAGE.md).

## Use it from apps

`pockettitan serve` starts a server on your Mac only. It speaks the **OpenAI** API (chat and Responses) and the
**Anthropic** API, with streaming and tool calling. The live dashboard has ready-to-copy setups for each app.

| Setting | Value |
|---|---|
| Address for OpenAI clients | `http://127.0.0.1:8000/v1` |
| Address for Anthropic clients | `http://127.0.0.1:8000` |
| API key | anything (it is not checked) |
| Model name | anything (the server has one model) |

| App | How to connect |
|---|---|
| Your scripts (`openai` or `anthropic` Python packages, `curl`) | the address above |
| Chat apps (Open WebUI, LibreChat) | add an OpenAI connection with the address above |
| Claude Code | set `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`; [full setup](docs/USAGE.md#coding-agents) |
| OpenAI Codex CLI | a provider in `~/.codex/config.toml` with `base_url = "http://127.0.0.1:8000/v1"` and `wire_api = "responses"`; [full setup](docs/USAGE.md#coding-agents) |
| OpenCode, Cline, Continue, Aider, Zed | an "OpenAI compatible" provider with the address above |

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(model="local", messages=[{"role": "user", "content": "Explain tides in two sentences."}])
print(r.choices[0].message.content)
```

**Coding agents need patience.** An agent first sends a long prompt with its instructions and tools (1,000 to 30,000
tokens, depending on the agent). The model reads all of it before the first word: on an 8 GB Mac that takes from seconds
to minutes. After that, each turn reads only what is new. Raise your app's time limit. Making long prompts fast is our next
goal. Not supported yet: images, several answers at once.

## Results in detail

Measured on a MacBook Air M2, 8 GB, internal SSD, with the IST-DASLab file used exactly as published.

| What | Result |
|---|---|
| Speed | **5.3 tokens/s** with other apps closed (5.29 and 5.30, medians of two 10-minute runs writing code); about 5.0 with a chat app open |
| Memory used by PocketTitan | **about 4 GB**, as macOS counts it (4.17 GB median, 4.21 GB peak over 10 minutes; 1.9 GB always in memory + 1.5 GB cache + working space). Very long prompts, such as those of coding agents, need more while they are read: we are measuring and reducing this |
| Swap | none with other apps closed (0 pages over 10 minutes) |
| Read from the SSD | about 158 MB per token |
| Same answers whatever the cache | 1,000 of 1,000 test questions give the same answer and the same probabilities, to the last bit, with a small or a large cache, with or without early reading |
| Quality vs llama.cpp on the same file | perplexity 7.27 vs 7.22 (+0.66 %); MMLU 79.4 % vs 80.0 % |

What to keep in mind:

- **Speed depends on the text.** These runs write code after a warm-up. Ten-minute runs on other kinds of text are
  still to do.
- **Reading your prompt is slow.** About 19 s for 700 tokens. A long document takes minutes before the first word.
- **Other apps cost speed.** On 8 GB, an open chat app or browser takes memory: speed drops to about 5.0 tokens/s and
  macOS starts to swap.
- **Quality vs llama.cpp:** the small gap comes from number precision inside the two engines, not from skipped work. Our
  pre-registered MMLU limit was 0.5 points; we missed it by 0.1 points. llama.cpp's own build options move its score
  between 79.0 % and 80.0 %.

## How it works

PocketTitan is not a general engine with a small-memory mode. It is built for one machine, an 8 GB Apple Silicon Mac. We
measured the Mac first, then built each part to fit it, and checked every change.

| We measured | We built |
|---|---|
| How fast the Mac's SSD reads at each read size | reads aligned to the Mac's 16 KB pages, one request per model part, a separate queue for urgent reads |
| How much memory macOS really leaves free on 8 GB | a cache with a hard byte limit; 1.5 GB is faster than 1.9 GB when other apps are open, because macOS swaps less |
| What the model will need next | early reading guided by the model's own next step: data read per token from 372 MB to 301 MB; with the compressed file and the other changes, 158 MB today |
| How the published file is laid out | custom GPU kernels that compute on it directly; nothing converted, 811 checks against the reference reader |
| How long prompts are read | prompts read in large chunks: 700 tokens from 101 s to 19 s |
| What coding agents send | two saved prompt states, so a short side request does not erase the main conversation: next turn from 93 s to 3.3 s |
| Where every millisecond of a token goes | 80 ms of GPU work is the floor; the rest is what we work on now |

**How we check:** answers must stay identical to the bit (1,000 of 1,000 test questions); quality is compared with
llama.cpp on the same file; every speed number comes from 10-minute A/B runs; the pass mark is written before the test.
Most ideas we test do not pass, and they are not adopted.

PocketTitan **combines known techniques** and tunes them for very small memory. We do not claim a new method.

## FAQ

**Can I run a 35B model on an 8 GB Mac?**
Yes. PocketTitan runs Qwen4-35B-A3B (a 15.5 GB file) on a MacBook Air M2 with 8 GB, using about 4 GB of memory, at
5.3 tokens/s. The model is a Mixture of Experts: only 3B of its 35B parameters work on each word, so the engine keeps the
rest on the SSD and reads the experts it needs, while the GPU works.

**Is the output the same as the original model?**
Yes, the same as the published file (IST-DASLab GSQ, 3-bit IQ3_XXS) read whole: 1,000 of 1,000 MMLU answers and
log-probabilities are identical at any cache size. No expert is skipped or replaced, and the weights are not re-quantized.

**How is it different from llama.cpp, Ollama, LM Studio or mlx-lm?**
They are made for models that fit in memory, and there they are faster. On an 8 GB Mac this model does not fit. PocketTitan
is built for that case: it streams experts from the SSD and keeps the most used ones in a 1.5 GB cache.

**Does it work with coding agents and chat apps?**
Yes. `pockettitan serve` speaks the OpenAI API (Chat Completions and Responses) and the Anthropic API, with streaming and
tool calling. Setups for Claude Code, Codex CLI, OpenCode, Cline, Zed, Open WebUI and others are in
[docs/USAGE.md](docs/USAGE.md).

**Does it need the internet?**
Only to download the model once. After that it runs fully offline, and nothing leaves your Mac.

**Which Macs are supported?**
Apple Silicon Macs (M1 or newer). It is measured on a MacBook Air M2 with 8 GB; Macs with more memory can use it for a
larger cache; we have not measured them yet. Intel Macs, Windows and Linux are not supported.

**Will other models come?**
Yes, that is the goal: big models on the Macs people already own. Qwen4-35B is the first.

## Credits

- The model weights: Qwen (Qwen4-35B-A3B) and [IST-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (the compressed file). Its quality against the full-precision model is their claim; we measure against their file.
- Ideas we build on: caching and reading from the SSD come from many earlier projects and papers.

## Documents

- [docs/MAC_QUICKSTART.md](docs/MAC_QUICKSTART.md): download Qwen4-35B and run the benchmark, step by step.
- [docs/ENGINEERING.md](docs/ENGINEERING.md): how it is built for the Mac, and how we check every change.
- [docs/USAGE.md](docs/USAGE.md): install and every setting.

**Did it run on your Mac?** Open an issue with the output of `pockettitan doctor --json` and the speed you saw. Results
from other Macs (M1, M3, M4) are the most useful contribution right now.

License: MIT.
