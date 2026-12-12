# Changelog

## [v0.3.0](https://github.com/ferdinandobons/pockettitan/releases/tag/v0.3.0) · 2026-12-12 · Pre-release

### Guided setup on Apple Silicon

You can now run `pockettitan` from any folder in a new Terminal window. The installer keeps Python dependencies inside the project and adds the PocketTitan command directory to your zsh or Bash profile. Keep the project folder in place.

#### Install or update

On an Apple Silicon Mac with Git and Python 3.12+, follow the [manual steps or copy the AI setup prompt](https://github.com/ferdinandobons/pockettitan/blob/v0.3.0/README.md#1-install-pockettitan).

To update a clean checkout on main, run these commands inside the project folder.

```sh
git pull --ff-only
sh scripts/install.sh
```

The installer reuses existing model files. For a new download, allow 40 GB of free space. After confirmation, setup fetches the Qwen4-35B-A3B weights, Q8_0 n-gram table and tokenizer from ISTA-DASLab on Hugging Face (about 37 GB). The source archives do not include the model. To resume an interrupted download, run `sh scripts/install.sh model`.

Open a new Terminal window and run `pockettitan doctor` to check readiness. Start with `pockettitan` or use `pockettitan --offline` to disable web and file tools.

This pre-release changes installation and download handling. Model quantization and inference behavior are unchanged.

## [v0.2.0](https://github.com/ferdinandobons/pockettitan/releases/tag/v0.2.0) · 2026-12-12 · Pre-release

### Faster startup on an 8 GB Mac

In four alternating offline terminal runs on one MacBook Air M2, the input prompt appeared in **13.1 seconds** on average with the new GGUF loader, down from **24.6 seconds** with the preceding loader. Both used the same Qwen4-35B-A3B GSQ files. PocketTitan skips unused tokenizer metadata on gguf 0.19.0 and packs dense 4-bit and 8-bit values directly. The published quantization and expert selection stay unchanged.

This measures startup. Long prompts still take time, and system swap activity varied and was higher in aggregate on the optimized runs. Results on other Macs may differ.

### Changes since v0.1.0

- Start a conversation with `pockettitan`. This replaces `pockettitan chat`. The dashboard and `monitor` command have been removed.
- Interactive GSQ chat can search the web and open public HTTPS pages automatically. **Use `pockettitan --offline` for private prompts.** Local file actions require approval.
- Thinking defaults to low. See reasoning and answers as they stream, with formatted Markdown, links and per-turn statistics.
- The Mac CLI checks for an existing chat before loading another model and watches for terminal disconnects.
- The local API server accepts larger bursts of incoming connections while keeping generation serialized.

### Install or upgrade

Follow the [Mac quick start](https://github.com/ferdinandobons/pockettitan/blob/v0.2.0/docs/MAC_QUICKSTART.md). For an existing clean checkout on main, exit chat, run `git pull --ff-only`, then `sh scripts/install.sh` and `source .venv/bin/activate`. Run `pockettitan --version` to verify the update. You can reuse the existing model files. The source archives do not include weights.

## [v0.1.0](https://github.com/ferdinandobons/pockettitan/releases/tag/v0.1.0) · 2026-12-11 · Pre-release

Initial Apple Silicon release with Qwen4-35B streaming, terminal chat, a local API server and the original dashboard.
