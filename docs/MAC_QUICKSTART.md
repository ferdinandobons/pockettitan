# Mac quick start: Qwen4-35B on an 8 GB Mac

This is how the exact GSQ engine runs today on a Mac with Apple silicon.
- Model: Qwen4-35B-A3B, ISTA-DASLab GSQ-RCO IQ3_XXS, unmodified weights.
- Experts are streamed from the internal SSD.
- No expert is skipped. Cache size and early reading do not change the output: 1,000/1,000 MMLU answers and
  log-probabilities identical, bit for bit.

`pockettitan` and `pockettitan serve` run it (section 3).

Measured on a MacBook Air M2 8 GB, macOS 27, MLX 0.32.5:
- about 5.0 tok/s decoding;
- 1.5 GB expert cache;
- about 158 MB read from the SSD per token.

The speed benchmark saves results in `results/mac_runs.jsonl`. Reading and writing are timed separately.
For long documents and follow-up questions see the [experimental measurements](ENGINEERING.md#long-document-tests).

## 1. Install

```bash
git clone https://github.com/ferdinandobons/pockettitan.git ~/PocketTitan
cd ~/PocketTitan
sh scripts/install.sh
```

If the installer finds an existing model and reports it ready, skip to section 3. Otherwise continue with section 2. The installer does not download weights.

The `mlx` extra brings MLX, mlx-lm, transformers and numpy. `gguf` (gguf-py) reads the GGUF headers; `huggingface_hub`
provides the `hf` command. Both are now in the `mlx` extra.

## 2. Download the model files (about 37 GB on disk)

Check for at least 40 GB free before downloading. The main file uses about 15.05 GB on disk after range selection.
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

Then download the small files that describe the model (config, tokenizer, chat template: about 23 MB) into the model
folder, and tell PocketTitan where the two GGUF files are with a file named `gsq.json`:

```bash
.venv/bin/hf download mlx-community/Qwen4-35B-A3B-4bit-text --include "*.json" "*.jinja" "*.txt" --local-dir ~/models/Qwen4-35B-A3B-GSQ
cat > ~/models/Qwen4-35B-A3B-GSQ/gsq.json <<JSON
{"gguf": "$HOME/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
 "ngram_gguf": "$HOME/models/Qwen4-35B-A3B-ngram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"}
JSON
```

Paths in `gsq.json` can be absolute or relative to the model folder. The folder needs no other files: every weight
comes from the GGUF files (checked on the test Mac with exactly these files).

Verify the local files and check disk speed before starting.

```bash
.venv/bin/pockettitan doctor --model ~/models/Qwen4-35B-A3B-GSQ --disk-test
```

## 3. Use it

Interactive GSQ chat can send searches to Bing and open public HTTPS pages automatically. Choose `--offline` for private work. Local file actions require approval.

```bash
source .venv/bin/activate
pockettitan    # talk in the terminal
pockettitan --offline   # no file or web tools
pockettitan serve --model ~/models/Qwen4-35B-A3B-GSQ    # a server for your apps (OpenAI and Anthropic APIs)
```

It sets itself up: a 1.5 GB cache on an 8 GB Mac, context up to 16,384 tokens, exact mode (nothing skipped). The first
answer starts after the model loads and the prompt is read. In two short sessions on the test Mac, loading took 23–24 seconds. Use `/stats` to see the time to the first model token after submission.

## 4. Measure the speed yourself (optional)

For free generation, this is the exact request used in the short December 12 check. The 256-token cap can interrupt the examples. The CLI reports time to first token after model loading, separately from decode speed.

```bash
pockettitan run --model ~/models/Qwen4-35B-A3B-GSQ --thinking off --temperature 0 --max-tokens 256 'Write a Python function that merges a list of overlapping integer intervals. Include a short docstring, handle empty input, and give three example calls. Return just the Python code.'
```

For repeatable sustained measurements, the next command uses teacher forcing. It feeds a fixed code sequence one token at a time for ten minutes and reports the median of one-minute decode windows. It writes one line of results to `results/mac_runs.jsonl`.

```bash
.venv/bin/python bench/mac_run.py speed --model ~/models/Qwen4-35B-A3B-GSQ --gguf ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --ngram_gguf ~/models/Qwen4-35B-A3B-ngram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --dense --skeleton --exact_slots --cache_gb 1.5 --soak 600 --soak_text bench/soak_texts/code.txt --name my_run
```

This runs for 10 minutes on a fixed text, as in our measurements. For a quick look, replace `--soak 600 --soak_text ...`
with `--prompt "Write a Python function that parses a CSV file." --tokens 128 --repeats 1`.

Requirements and limits:
- Keep at least ~3 GB free on the SSD.
- Close other heavy apps: on 8 GB, memory used by other apps costs speed.
- Do not run two engines at once.
