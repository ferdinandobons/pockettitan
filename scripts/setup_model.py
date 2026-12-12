"""Interactive first-run setup for the default Mac GSQ model. Never downloads unattended."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".venv/bin/pockettitan"
MODEL = "Qwen4-35B-A3B-GSQ"
MAIN = MODEL + "-RCO-IQ3_XXS"
TABLE = "Qwen4-35B-A3B-ngram"
REPO = "ISTA-DASLab/" + MODEL + "-RCO-GGUF"
METADATA = "mlx-community/Qwen4-35B-A3B-4bit-text"
WEIGHTS = Path(MAIN + "-partial") / (MAIN + "-00001-of-00002.gguf")
NGRAM = Path(TABLE) / "ngram" / (TABLE + "-Q8_0.gguf")
PARTS = (
    ("Experts", WEIGHTS, r"^blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight$"),
    ("Other model weights", WEIGHTS, r"^(?!blk\.40\.)(?!.*_exps\.weight$)"),
    ("Q8_0 n-gram table", NGRAM, "per_layer_token_embd"),
)
RESUME = "Run sh scripts/install.sh model from the project folder to continue."


def download(base):
    for i, (label, path, pattern) in enumerate(PARTS, 1):
        print(f"[{i}/4] {label}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "bench/gguf_fetch.py"), REPO,
                        Path(*path.parts[1:]).as_posix(), str(base / path.parts[0]),
                        "--tensors", pattern, "--reserve-gb", "3"], check=True)
    print("[4/4] Configuration and tokenizer", flush=True)
    if shutil.disk_usage(base).free < 3_100_000_000:
        raise OSError("Free more disk space for the tokenizer and the 3 GB reserve.")
    staged = base / ("." + MODEL + ".setup")
    if staged.is_symlink():
        raise OSError(f"Refusing to write through a link at {staged}.")
    subprocess.run([str(CLI.with_name("hf")), "download", METADATA, "--include", "*.json", "*.jinja",
                    "*.txt", "--local-dir", str(staged)], check=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (staged / name).is_file():
            raise OSError(f"Missing {name} in the metadata download.")
    manifest = {"gguf": str(Path("..") / WEIGHTS), "ngram_gguf": str(Path("..") / NGRAM)}
    target = staged / "gsq.json"
    if target.exists():
        if target.is_symlink() or json.loads(target.read_text()) != manifest:
            raise OSError(f"Existing configuration at {target} differs. Check it before continuing.")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=staged) as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, target)  # Atomic and refuses to replace an existing configuration.
    if (base / MODEL).exists():
        raise OSError("The model folder now exists. Check its contents before continuing.")
    staged.rename(base / MODEL)


def setup(approved=False):
    base = Path.home() / "models"
    custom = os.environ.get("POCKETTITAN_MODEL")
    if custom == "":
        os.environ.pop("POCKETTITAN_MODEL", None)
    model = Path(custom).expanduser() if custom else base / MODEL
    if custom or model.exists():
        if not (model / "config.json").is_file():
            raise OSError(f"Check {model}. No config.json found. Existing folders are preserved. "
                          "Check POCKETTITAN_MODEL or see docs/MAC_QUICKSTART.md, step 2.")
    else:
        subprocess.run([str(CLI), "doctor"], check=True)
        print(f"\nPocketTitan needs a model. Default folder: {model}")
        print("Hugging Face · ISTA-DASLab Qwen4-35B-A3B GSQ IQ3_XXS (15.05 GB) "
              "+ Q8_0 n-gram table (21.76 GB) + mlx-community configuration (23 MB).")
        print("About 37 GB on disk. Existing files elsewhere? Set POCKETTITAN_MODEL to their folder.")
        volume = base if base.is_dir() else base.parent
        credit = 0
        staged = base / ("." + MODEL + ".setup")
        if staged.is_symlink() or model.is_symlink():
            raise OSError("Check the model and staging folder links before downloading.")
        for path in (base / WEIGHTS, base / NGRAM):
            if path.is_symlink() or Path(str(path) + ".ranges.json").is_symlink():
                raise OSError(f"Check the model file links at {path} before downloading.")
            if path.is_file():
                if not Path(str(path) + ".ranges.json").is_file():
                    raise OSError(f"Found {path} without a download manifest. See docs/MAC_QUICKSTART.md.")
                info = path.stat()
                credit += min(getattr(info, "st_blocks", 0) * 512, info.st_size)
        free = shutil.disk_usage(volume).free
        needed = max(3_100_000_000, 40_000_000_000 - credit)
        print(f"{free / 1e9:.1f} GB free. Allow {needed / 1e9:.1f} GB including a 3 GB reserve.")
        if not CLI.with_name("hf").is_file():
            raise OSError("The hf command is missing. Run sh scripts/install.sh to repair the installation.")
        if not approved and not (sys.stdin.isatty() and sys.stdout.isatty()):
            print("Model setup skipped in noninteractive mode. " + RESUME)
            return
        if free < needed:
            if approved:
                raise OSError("Insufficient disk space. No model downloaded.")
            print("Insufficient disk space. No model downloaded. " + RESUME)
            return
        if not approved:
            try:
                answer = input("Download or resume all model files now? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Model setup skipped. " + RESUME)
                return
        download(base)
    print(f"Checking model files in {model} ...", flush=True)
    subprocess.run([str(CLI), "doctor", "--model", str(model), "--disk-test"], check=True)
    print("\nOpen a new Terminal window and type pockettitan.")
    print("Chat can search the web automatically. For private prompts use pockettitan --offline")


if __name__ == "__main__":
    try:
        import argparse
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--download-model", action="store_true")
        setup(approved=parser.parse_args().download_model)
    except KeyboardInterrupt:
        sys.exit("Setup interrupted. " + RESUME)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
        sys.exit(f"Setup stopped: {exc}\n{RESUME}")
