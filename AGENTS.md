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

## 2. Install (one command)

From the repository folder (after `git clone https://github.com/ferdinandobons/pockettitan && cd pockettitan`):

```
sh scripts/install.sh
source .venv/bin/activate
```

The script checks Python 3.12+, creates `.venv`, installs the packages and checks the platform with `pockettitan doctor`. It includes a disk test when it finds the model. If
Python is missing, ask the person to install Python 3.12 from python.org, then run the script again. Activate the
environment (`source .venv/bin/activate`) in every new terminal.

## 3. Download Qwen4-35B (ask first)

Follow **docs/MAC_QUICKSTART.md, section 2**, exactly: three `bench/gguf_fetch.py` commands download only the parts of
the ISTA-DASLab files that the engine uses (15.05 GB main + 21.76 GB table; they resume if interrupted), then one `hf download` fetches the
small description files (about 23 MB) and a `gsq.json` file tells PocketTitan where the model files are. The model
folder is `~/models/Qwen4-35B-A3B-GSQ`.

## 4. First answer, then daily use

```
pockettitan    # conversation in the terminal; /help for commands, /exit to leave
pockettitan --offline   # no file or web tools
pockettitan serve --model ~/models/Qwen4-35B-A3B-GSQ    # for apps and agents: OpenAI and Anthropic APIs on port 8000
pockettitan monitor                                      # live dashboard at http://127.0.0.1:8765
```

Tell the person what to expect:
- Interactive GSQ chat can search Bing and open public HTTPS pages automatically. Choose `--offline` for private prompts.
- Loading took 23–24 s on the test Mac and may take longer. The first answer starts after the prompt is read, then the text comes at about 5 tokens per
  second. That is normal for a model larger than the memory.
- PocketTitan uses about 4 GB of memory. Closing other heavy apps (browsers, chat apps) makes it faster.
- It always runs the full model: nothing is skipped.

The server speaks the OpenAI API (base URL http://127.0.0.1:8000/v1, chat and Responses) and the Anthropic API
(http://127.0.0.1:8000), with tool calling, so chat apps, scripts and coding agents can use it. Its first line prints the
context length (max_ctx): configure the app with that number. The dashboard has ready-to-copy setups for each app; more
in docs/USAGE.md, section "Coding agents". Warn the person: an agent's first request reads its instructions (1,000 to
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
