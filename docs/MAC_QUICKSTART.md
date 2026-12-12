# Mac quick start: Qwen4-35B on an 8 GB Mac

Use an Apple Silicon Mac (M1 or newer) with Git and [Python 3.12 or newer](https://www.python.org/downloads/). These steps use the published ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS weights and Q8_0 n-gram table. PocketTitan streams experts from the SSD and runs every selected expert in exact mode.

Already installed PocketTitan? Run `cd ~/PocketTitan` in Terminal and continue with [the model download](#2-download-the-model-files-about-37-gb-on-disk) or [start a chat](#3-use-it) if the model is ready.

## 1. Install

Use the [copyable AI prompt](../README.md#1-install-pockettitan) or run the commands below. The installer adds a user-only shortcut to the project’s private Python environment. It updates `~/.zshrc` for zsh or your Bash login profile. Keep the project folder in place.

```bash
git clone https://github.com/ferdinandobons/pockettitan.git ~/PocketTitan &&
cd ~/PocketTitan &&
sh scripts/install.sh &&
export PATH="$HOME/.local/share/pockettitan/bin:$PATH"
```

After the platform check, the installer offers to download the model if needed. Type **y** to accept or press Enter to skip. If the final result is `ready`, [start a chat](#3-use-it). If you already have the model elsewhere, [set the model path](../README.md#2-check-whether-the-model-is-ready). For `NOT ready`, [check the error](#troubleshooting) before proceeding.

## 2. Download the model files (about 37 GB on disk)

**Only needed if you skipped the download or it stopped.** From the project folder, run this command and confirm once. No need to reinstall the app.

```sh
sh scripts/install.sh model
```

The installer shows the free space and asks before downloading the model from Hugging Face. It fetches the ISTA-DASLab weights (15.05 GB), Q8_0 n-gram table (21.76 GB) and mlx-community configuration and tokenizer (about 23 MB). It creates `gsq.json` and checks both files. A new download needs 40 GB free. Keep the partial files and their `.ranges.json` records to resume. Noninteractive runs skip the download unless explicitly authorized with `--download-model`.

<details>
<summary>Manual download and custom configuration</summary>

Run the commands below from the project folder, in order. Check available space on the volume that holds your models.

```sh
df -h ~
```

Allow **40 GB free** before starting a new download from Hugging Face. If a command fails, stop and resolve the error before continuing. To resume an interrupted transfer, run the same command again. Keep the partial files and their `.ranges.json` manifests together.

The main file uses about 15.05 GB on disk after range selection.
The Q8_0 n-gram table adds 21.76 GB. Keep at least 3 GB free after the download.

The GGUF files are fetched **in part**, by HTTP ranges, with `bench/gguf_fetch.py`.
- Only the tensors the engine uses are downloaded.
- The local file keeps the original size and offsets (a sparse file).
- Regions never downloaded read as zeros and are never used.
- Resumable: finished ranges are listed in `<file>.ranges.json`.

The first two commands fetch from the main GGUF; the third from the n-gram GGUF.
1. The routed experts of layers 0-39.
2. Every other tensor except layer 40, which is the MTP head and is not used.
3. Only the per-layer token embedding table of the n-gram GGUF.

```bash
.venv/bin/python bench/gguf_fetch.py ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial --tensors '^blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight$'
```

```bash
.venv/bin/python bench/gguf_fetch.py ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial --tensors '^(?!blk\.40\.)(?!.*_exps\.weight$)'
```

```bash
.venv/bin/python bench/gguf_fetch.py ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf ~/models/Qwen4-35B-A3B-ngram --tensors per_layer_token_embd
```

Download the configuration, tokenizer and chat template from mlx-community (about 23 MB). The file filters exclude the 4-bit model weights.

```bash
.venv/bin/hf download mlx-community/Qwen4-35B-A3B-4bit-text --include "*.json" "*.jinja" "*.txt" --local-dir ~/models/Qwen4-35B-A3B-GSQ
```

Create `gsq.json` for the default paths. Skip this block if you already have a custom configuration.

```bash
cat > ~/models/Qwen4-35B-A3B-GSQ/gsq.json <<'JSON'
{"gguf": "../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
 "ngram_gguf": "../Qwen4-35B-A3B-ngram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"}
JSON
```

Paths in `gsq.json` can be absolute or relative to the model folder. The configuration above uses relative paths. All weights come from the two GGUF files.

Verify the local files and check disk speed before starting.

```bash
.venv/bin/pockettitan doctor --model ~/models/Qwen4-35B-A3B-GSQ --disk-test
```

</details>

## 3. Use it

Once the check says `ready`, type this in any new Terminal window.

```sh
pockettitan
```

Standard chat can search Bing and open public HTTPS pages automatically. Local file actions require approval. Use `pockettitan --offline` to disable web and file tools.

At `[You]`, ask a short question. Use `/stats` for speed, memory and time to first token, `/new` to clear the conversation and `/exit` to quit. The model loads once per session. Reading your first prompt takes additional time.

On the test MacBook Air M2 with 8 GB, the automatic plan selected a 1.5 GB expert cache and a 16,384-token context. Two offline launches with the updated loader took 13.1 and 13.2 seconds to reach the input prompt. These measurements used the default model folder with the saved expert profile disabled. Other apps can affect both load time and generation speed.

To connect an app or coding agent, exit chat first and follow [the local server instructions](../README.md#use-it-from-apps).

## 4. Measure the speed yourself (optional)

Exit any running chat with `/exit` first. Run one test at a time from the project folder.

For free generation, this is the exact request used in the short December 12 check. The 256-token cap can interrupt the examples. The CLI reports time to first token after model loading, separately from decode speed.

```bash
pockettitan run --model ~/models/Qwen4-35B-A3B-GSQ --thinking off --temperature 0 --max-tokens 256 'Write a Python function that merges a list of overlapping integer intervals. Include a short docstring, handle empty input, and give three example calls. Return just the Python code.'
```

For repeatable sustained measurements, the next command uses teacher forcing. It feeds a fixed code sequence one token at a time for ten minutes and reports the median of one-minute decode windows. It writes one line of results to `results/mac_runs.jsonl`.

```bash
.venv/bin/python bench/mac_run.py speed --model ~/models/Qwen4-35B-A3B-GSQ --gguf ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --ngram_gguf ~/models/Qwen4-35B-A3B-ngram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --dense --skeleton --exact_slots --cache_gb 1.5 --soak 600 --soak_text bench/soak_texts/code.txt --name my_run
```

For a quick look, replace `--soak 600 --soak_text ...`
with `--prompt "Write a Python function that parses a CSV file." --tokens 128 --repeats 1`.

Keep at least 3 GB free on the SSD. Close other heavy apps for more consistent results. See [long-document tests](ENGINEERING.md#long-document-tests) for prompt processing and follow-up timings.

## Troubleshooting

| What you see | What to do |
|---|---|
| The wrong version starts | Run `type -a pockettitan`. An existing shell alias or function can override the shortcut. Use `~/PocketTitan/.venv/bin/pockettitan` directly or update the conflicting alias. |
| `command not found: pockettitan` | Open a new Terminal window or run `export PATH="$HOME/.local/share/pockettitan/bin:$PATH"`. Check that the project folder has not moved. |
| `No model found` | Finish step 2 or specify an existing folder with `pockettitan --model /path/to/model-folder`. |
| Missing GGUF data | Check both paths in `gsq.json`. Resume the corresponding download in step 2, then repeat the model check. |
| `no configuration fits` | Close memory-heavy apps and try again. |
| Another chat is active | Press Enter to cancel. Use `close PID` only if you can discard that conversation. Running both chats with `keep` uses extra RAM. |

For a diagnostic report, run `.venv/bin/pockettitan doctor --model ~/models/Qwen4-35B-A3B-GSQ --json` from the project folder. Review local paths before sharing it.
