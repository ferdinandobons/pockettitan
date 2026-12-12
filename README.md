<p align="center"><img src="docs/brand/logo2d_1_lockup.png" alt="PocketTitan" width="440"></p>

<h3 align="center">Big AI models on an 8 GB Mac.<br>No skipped experts, no extra quantization, no shortcuts.</h3>

<p align="center">
PocketTitan is an open-source inference engine for Apple Silicon, built with MLX and custom Metal kernels.<br>
It runs Qwen4-35B-A3B on an 8 GB Mac by streaming experts from the SSD. The model files take up 36.81 GB on disk.
</p>

<p align="center">
<a href="https://github.com/ferdinandobons/pockettitan/releases/tag/v0.3.0"><b>Latest pre-release · v0.3.0</b></a> · <a href="CHANGELOG.md">Changelog</a> · <a href="#quick-start"><b>Quick start</b></a> · <a href="#no-shortcuts">No shortcuts</a> · <a href="#why-not-just-a-small-model">Why not a small model?</a> · <a href="#fast-or-exact-every-engine-chooses">Fast or exact</a> · <a href="#use-it-from-apps">Use it from apps</a> · <a href="#results-in-detail">Results</a> · <a href="#how-it-works">How it works</a> · <a href="#faq">FAQ</a>
</p>

| Test machine | RAM during generation | Decode speed | MMLU (1,000 questions) |
|---|---|---|---|
| MacBook Air M2, 8 GB | About 4 GB | 5.3 tokens/s | 79.4% |

> **Experimental.** We measured decode speed on a fixed code sequence with other apps closed. Chat speed varies with the prompt and available memory. All Mac results come from one M2 Air. See [measurements and limitations](#results-in-detail).

---

## Quick start

You need an **Apple Silicon Mac** (M1 or newer), Git and [Python 3.12 or newer](https://www.python.org/downloads/). The first model download needs **40 GB of free space** after installation. If you already have the model, you can reuse it.

### 1. Install PocketTitan

Choose one method. Both keep Python dependencies inside the project and register only the `pockettitan` command for your user account. Keep the project folder in place. The installer adds one PATH line to your zsh or Bash login profile.

**With an AI assistant** · Copy this prompt into Codex, Claude Code or Cursor on your Mac.

```text
Install PocketTitan on my Mac from https://github.com/ferdinandobons/pockettitan.
Reuse my checkout and model files if available. Follow AGENTS.md.
Check disk space and ask before downloading Qwen4 and its n-gram table
from Hugging Face (ISTA-DASLab, about 37 GB including tokenizer files).
After I agree, use sh scripts/install.sh --download-model.
Verify the model with doctor and check that pockettitan works in a new
Terminal window outside the project. Tell me how to start a chat.
```

**Manually** · Open Terminal and run this once. Type **y** to download the weights, n-gram table and tokenizer together. Press Enter to skip. The installer checks existing models locally.

```sh
git clone https://github.com/ferdinandobons/pockettitan.git ~/PocketTitan &&
cd ~/PocketTitan &&
sh scripts/install.sh &&
export PATH="$HOME/.local/share/pockettitan/bin:$PATH"
```

Skipped the download or lost your connection? Run `sh scripts/install.sh model` in the project folder to resume without reinstalling.

Already cloned the repository? Run `sh scripts/install.sh` from your existing project folder and use that folder in place of `~/PocketTitan` below. If installation stops before printing a result, fix the reported error and run the installer again.

### 2. Check whether the model is ready

Look for the `result` line in the installer output. By default the installer looks in `~/models/Qwen4-35B-A3B-GSQ`.

| Result | Next step |
|---|---|
| `platform ready` | Your Mac passed the platform check. If you have the model elsewhere, use the instructions below. Otherwise [download Qwen4-35B and verify the files](docs/MAC_QUICKSTART.md#2-download-the-model-files-about-37-gb-on-disk). Return here when the check says `ready`. |
| `ready` | The model passed the checks. Go to step 3. |
| `NOT ready` | Read the problem above the result. [Troubleshooting](docs/MAC_QUICKSTART.md#troubleshooting) covers common setup errors. |

<details>
<summary>Already have the model elsewhere?</summary>

Skip the download. Set the path to the folder containing `config.json` and `gsq.json` in your Terminal window. Replace the example path with yours and repeat the `export` line in each new window.

```sh
export POCKETTITAN_MODEL="/path/to/model-folder"
.venv/bin/pockettitan doctor --model "$POCKETTITAN_MODEL"
```

</details>

### 3. Start a chat

Standard chat can send searches to Bing and open public HTTPS pages automatically. Local file actions require approval. For a private chat without web or file tools, replace the last line with **`pockettitan --offline`**.

Once the check says `ready`, open Terminal in any folder and run this command. No environment activation is needed.

```sh
pockettitan
```

When you see `[You]`, try **Explain why the sky is blue in two sentences.** Type `/stats` to see speed and memory, `/help` for commands or `/exit` to quit. The first reply can take longer while the model reads the prompt.

To connect an app instead, see [Use it from apps](#use-it-from-apps).

### Upgrade or uninstall

For an existing clean checkout on `main`, exit chat, stop any running server and run these commands from the project folder. Existing model files can be reused.

```sh
git pull --ff-only
sh scripts/install.sh
.venv/bin/pockettitan --version
```

If you are upgrading from v0.1.0, use `pockettitan` in place of `pockettitan chat`. The dashboard and `monitor` command have been removed. The local API server accepts larger connection bursts and still runs one generation at a time.

To uninstall the package from this project environment, run `.venv/bin/python -m pip uninstall pockettitan`. To remove the shortcut, remove the `# PocketTitan` PATH line from your shell profile and the `~/.local/share/pockettitan/bin/pockettitan` symlink. This leaves the model files, project folder and your data in `~/.pockettitan` intact.

## What makes PocketTitan different

On one MacBook Air M2 with 8 GB, two offline launches averaged **13.1 seconds to the input prompt**, compared with 24.6 seconds for two alternating runs with the previous loader. The new loader avoids decoding unused tokenizer metadata with gguf 0.19.0 and packs dense 4-bit and 8-bit values directly. Both versions used the same weights. System swap writes were higher in aggregate on the new loader runs. This comparison measures startup only.

PocketTitan combines three techniques to run the published Qwen4 weights on an 8 GB Mac.

- **Read only the parts needed now.** The most frequently used experts stay in RAM. The engine starts likely SSD reads while the GPU works and gives confirmed requests priority. A wrong prediction costs time, never a skipped calculation.
- **Compute directly on the published expert weights.** Metal kernels handle the mixed quantization formats without creating a second converted model.
- **Keep the conversation ready.** A follow-up can reuse work from the previous turn. Short side requests can leave a longer conversation in memory when space permits.

In [experimental long-document tests](docs/ENGINEERING.md#long-document-tests), the first token arrived about **33% sooner** on both code and Italian prose. In a separate eight-session test, optional automatic selection reduced the first wait from 390 to 269 seconds on code. The follow-up started about 0.15 seconds later on average and used slightly more memory. Writing speed is reported separately below.

## No shortcuts

The main file alone exceeds the Mac’s RAM. Here is what the exact GSQ path preserves when memory is tight.

| Common shortcut | PocketTitan |
|---|---|
| Skip experts, or use fewer than the model asks for (lower top-k) | every routed expert is read and computed |
| Swap a missing expert for a cached one, or guess its output | never: a missing expert is always read from the SSD |
| Re-quantize the weights smaller (2-bit, 1-bit) | the published [ISTA-DASLab GSQ file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) is used exactly as released (3-bit IQ3_XXS) |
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
| **Qwen4-35B (GSQ IQ3_XXS, 36.81 GB including the table), with PocketTitan** | **no, so PocketTitan streams it** | **79.4 %** (llama.cpp on the same file: 80.0 %) |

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

These figures span different machines, models and settings. A direct speed comparison requires the same hardware, weights and workload.

We measured the effect of skipping experts inside PocketTitan. For each token, the model picks 8 experts and
gives each one a weight. "Skipping" means: if an expert is not in memory and its weight is small, leave it out instead of
reading it from the SSD. The bigger the cut-off, the more is skipped and the faster it goes.

| What is skipped | Correct answers (MMLU, 1,000 questions) | Same answer as the full model |
|---|---|---|
| **nothing (PocketTitan)** | **77.3 %** | **100 %** |
| experts with weight under 7 % | 76.5 % | 92 % |
| experts with weight under 10 % | 69.9 % | 79 % |
| experts with weight under 15 % | 30.9 % | 34 % |

Measured on Qwen4-35B (MLX 4-bit version), with 15 % of the experts in memory. A little skipping costs almost nothing;
more skipping, where the real speed-up is, makes quality fall fast. PocketTitan uses every selected expert in exact mode. Numerical differences between engines can still change an answer.

## Is it for you?

| Good fit | Not a good fit |
|---|---|
| You have an 8 GB Apple Silicon Mac and want a strong model that runs fully offline | You want fast chat: a small model that fits in memory answers much faster |
| You want local-only chat with `pockettitan --offline` | Your Mac has enough memory for the whole model: an in-memory engine (llama.cpp, mlx-lm, ds4) is faster |
| You can wait: 5 tokens/s is about 18,000 tokens an hour, fine for jobs you leave running | You need long prompts read fast: the prompt is read slowly |
| You want to keep the published weights without further quantization | You have a PC, or a Mac with an Intel chip: not supported |

## Standalone tools

Files default to `~/.pockettitan/files`. To select an existing folder instead, run the following command from that folder.

```sh
pockettitan --folder .
```

Thinking defaults to `low`. Reasoning and answers appear as they are generated. Use `/thinking hide` to hide reasoning, `/thinking off` to disable it and `/stats` to check memory and speed.
Avoid sending sensitive prompts or private links when web tools are enabled. Reading or creating a local file requires a code. Approving a file read pauses web access until `/new`.
See [permissions and limits](docs/USAGE.md#standalone-tools).

On macOS, starting another chat prompts you before loading a second model. Press Enter to cancel, type `keep` to run both or `close PID` with the displayed number to end the previous chat and discard its unsaved conversation.

## Use it from apps

Exit chat with `/exit` to free memory. From the project folder with the environment active, run this in Terminal and leave it open while your app connects. Replace the model path if you chose a different folder.

```sh
pockettitan serve --model ~/models/Qwen4-35B-A3B-GSQ
```

`pockettitan serve` starts a server on your Mac only. It speaks the **OpenAI** API (chat and Responses) and the
**Anthropic** API, with streaming and tool calling. See [app setup instructions](docs/USAGE.md#coding-agents).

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
| Pi coding agent | configure an OpenAI-compatible provider with the address above. See [setup](docs/USAGE.md#coding-agents). |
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

Measured on a MacBook Air M2, 8 GB, internal SSD, with the ISTA-DASLab file used exactly as published.

| What | Result |
|---|---|
| Speed | **5.3 tokens/s** with other apps closed (5.29 and 5.30, medians of 60-second windows in two 10-minute fixed code runs); about 5.0 with a chat app open |
| Memory used by PocketTitan | **about 4 GB**, as macOS counts it (4.17 GB median, 4.21 GB peak over 10 minutes; 1.9 GB always in memory + 1.5 GB cache + working space). Very long prompts, such as those of coding agents, need more while they are read: we are measuring and reducing this |
| Swap | none with other apps closed (0 pages over 10 minutes) |
| Read from the SSD | about 158 MB per token |
| Same answers whatever the cache | 1,000 of 1,000 test questions give the same answer and the same probabilities, to the last bit, with a small or a large cache, with or without early reading |
| Quality vs llama.cpp on the same file | perplexity 7.27 vs 7.22 (+0.66 %); MMLU 79.4 % vs 80.0 % |

What to keep in mind:

- **Speed depends on the text.** These runs feed a fixed code sequence one token at a time after a warm-up (teacher forcing). In a separate free-generation run with Codex open, PocketTitan decoded at **4.51 tokens/s** and reached the 256-token limit. The 58-token Python request took 7.7 s to the first token after loading. See the [reproduction command](docs/MAC_QUICKSTART.md#4-measure-the-speed-yourself-optional). Ten-minute runs on other kinds of text are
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
llama.cpp on the same file. Sustained writing tests run for 10 minutes per configuration. Document tests time a fixed input and response length.
Most ideas we test do not pass, and they are not adopted.

PocketTitan **combines known techniques** and tunes them for very small memory. We do not claim a new method.

## FAQ

**Can I run a 35B model on an 8 GB Mac?**
Yes. PocketTitan runs Qwen4-35B-A3B (15.05 GB of main weights on disk plus a 21.76 GB table) on a MacBook Air M2 with 8 GB, using about 4 GB of memory, at
5.3 tokens/s on the fixed code benchmark. The model is a Mixture of Experts: only 3B of its 35B parameters work on each word, so the engine keeps the
rest on the SSD and reads the experts it needs, while the GPU works.

**Is the output the same as the original model?**
Across the cache sizes tested in PocketTitan, all 1,000 MMLU answers and log-probabilities matched bit for bit.
The engine keeps the published GSQ weights and computes every routed expert. Other engines can differ in numerical precision.

**How is it different from llama.cpp, Ollama, LM Studio or mlx-lm?**
PocketTitan targets a specific case, running a model much larger than unified memory. It streams experts from the SSD
and keeps frequently used ones in a 1.5 GB cache on the 8 GB Mac. We have yet to benchmark every engine on that same setup.

**Does it work with coding agents and chat apps?**
Yes. `pockettitan serve` speaks the OpenAI API (Chat Completions and Responses) and the Anthropic API, with streaming and
tool calling. Setups for Claude Code, Codex CLI, OpenCode, Cline, Zed, Open WebUI and others are in
[docs/USAGE.md](docs/USAGE.md).

**Does it need the internet?**
After the model download, local inference works offline. In interactive Qwen4 GSQ, the chosen search service receives queries and websites receive page requests automatically. External clients have their own network settings.

**Which Macs are supported?**
Apple Silicon Macs (M1 or newer). It is measured on a MacBook Air M2 with 8 GB; Macs with more memory can use it for a
larger cache; we have not measured them yet. Intel Macs, Windows and Linux are not supported.

**Will other models come?**
Yes, that is the goal: big models on the Macs people already own. Qwen4-35B is the first.

## Credits

- The model weights: Qwen (Qwen4-35B-A3B) and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (the compressed file). Its quality against the full-precision model is their claim; we measure against their file.
- Ideas we build on: caching and reading from the SSD come from many earlier projects and papers.

## Documents

- [docs/MAC_QUICKSTART.md](docs/MAC_QUICKSTART.md): download Qwen4-35B and run the benchmark, step by step.
- [docs/ENGINEERING.md](docs/ENGINEERING.md): how it is built for the Mac, and how we check every change.
- [docs/USAGE.md](docs/USAGE.md): install and every setting.

**Did it run on your Mac?** Open an issue with the output of `pockettitan doctor --json` and the speed you saw. Results
from other Macs (M1, M3, M4) are the most useful contribution right now.

License: MIT.
