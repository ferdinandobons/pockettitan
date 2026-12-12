# Setting up PocketTitan: instructions for an AI assistant

You are helping a person install and run PocketTitan on their own Mac. Follow these steps in order. Run the commands
yourself when you can; explain each step in one plain sentence. The person may not be technical.

## Rules

- **Ask before any model download**: say what it is, where it comes from (Hugging Face, ISTA-DASLab) and its size
  (about 37 GB on disk for Qwen4-35B including the Q8_0 n-gram table).
- Never delete files, never use `sudo`/administrator rights, never change system settings.
- Keep at least 3 GB of the disk free after every step. Check free space before downloading.
- Supported: **Macs with Apple Silicon (M1 or newer)**, made for 8 GB. Measured only on a MacBook Air M2 with 8 GB.
  Windows, Linux and Intel Macs are not supported: say so and stop.
- If a step fails, show the error, explain it, and use the table at the end. Do not work around the checks.

## 1. Check the Mac

Run `uname -m`. It must print `arm64`. Run `df -h ~` and check there are at least 40 GB free before downloading
(about 37 GB for the model files, plus 3 GB to keep free).

## 2. Install PocketTitan

Reuse the checkout if present. Otherwise clone `https://github.com/ferdinandobons/pockettitan.git` into `~/PocketTitan`. Work from the repository folder. Check for an existing model in `~/models/Qwen4-35B-A3B-GSQ` or `POCKETTITAN_MODEL`. Explain that setup creates a private environment and adds a user-only command directory to the zsh or Bash profile. No global Python changes are needed.

## 3. Download Qwen4-35B (ask first)

- With an existing model, run `sh scripts/install.sh` to install dependencies and check the files.
- If missing, explain the Hugging Face download (ISTA-DASLab weights 15.05 GB, Q8_0 n-gram table 21.76 GB, mlx-community metadata about 23 MB). Ask explicitly before downloading. Only after approval run `sh scripts/install.sh --download-model`. To install just the tool with no prompt, use `sh scripts/install.sh </dev/null`.
- Check the final result. Only `ready` confirms model setup. Use [the Mac quick start](docs/MAC_QUICKSTART.md) for recovery. Never change system settings or install packages into global Python.
- Verify `pockettitan --version` and `pockettitan doctor --model ~/models/Qwen4-35B-A3B-GSQ` from outside the checkout in a fresh interactive login shell. Substitute the custom model path if set. No activation is needed.

## 4. First answer, then daily use

```
pockettitan    # conversation in the terminal; /help for commands, /exit to leave
pockettitan --offline   # no file or web tools
pockettitan serve --model ~/models/Qwen4-35B-A3B-GSQ    # for apps and agents: OpenAI and Anthropic APIs on port 8000
```

Tell the person what to expect:
- Interactive GSQ chat can search Bing and open public HTTPS pages automatically. Choose `--offline` for private prompts.
- Loading took 23–24 s on the test Mac and may take longer. The first answer starts after the prompt is read, then the text comes at about 5 tokens per
  second. That is normal for a model larger than the memory.
- PocketTitan uses about 4 GB of memory. Closing other heavy apps (browsers, chat apps) makes it faster.
- It always runs the full model: nothing is skipped.

The server speaks the OpenAI API (base URL http://127.0.0.1:8000/v1, chat and Responses) and the Anthropic API
(http://127.0.0.1:8000), with tool calling, so chat apps, scripts and coding agents can use it. Its first line prints the
context length (max_ctx): configure the app with that number. See the app setup examples in docs/USAGE.md, section "Coding agents". Warn the person: an agent's first request reads its instructions (1,000 to
30,000 tokens depending on the agent), which can take minutes; later turns read only what is new.

## When something goes wrong

| Message | What to do |
|---|---|
| `uname -m` prints `x86_64` | Intel Mac: not supported |
| `no configuration fits` | Close other programs (browsers use a lot of memory) and retry |
| `gsq.json` not found, or a GGUF path error | Check the paths in `~/models/Qwen4-35B-A3B-GSQ/gsq.json` (docs/MAC_QUICKSTART.md, section 2) |
| A download stops | Run the same `gguf_fetch.py` command again: it resumes |
| Very slow, disk busy | Expected while the cache warms up; `pockettitan doctor --model ~/models/Qwen4-35B-A3B-GSQ --disk-test` shows the disk speed |
| Anything else | Run `pockettitan doctor --json`, show it to the person and suggest opening an issue on GitHub with it |
