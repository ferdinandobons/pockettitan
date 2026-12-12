"""Expose only PocketTitan to the current user's shell, without activating Python."""
import os
import shutil
from pathlib import Path
import sys

BIN = ".local/share/pockettitan/bin"
LINE = 'export PATH="$HOME/' + BIN + ':$PATH"  # PocketTitan'


def install(cli, home, shell, zdotdir=None):
    if not cli.is_file() or not os.access(cli, os.X_OK):
        raise OSError(f"Missing executable: {cli}. Run sh scripts/install.sh first.")
    previous = shutil.which("pockettitan")
    if previous and Path(previous).resolve() != cli.resolve():
        print(f"⚠️  Existing command at {previous} will stay in place. "
              "New Terminal windows will prefer this installation.")
    folder = home / BIN
    command = folder / "pockettitan"
    folder.mkdir(mode=0o755, parents=True, exist_ok=True)
    if folder.is_symlink() or any(p.name != command.name for p in folder.iterdir()):
        raise OSError(f"Expected a dedicated PocketTitan command folder: {folder}")
    if not command.is_symlink() and not command.exists():
        command.symlink_to(cli)
    elif not command.is_symlink() or command.resolve() != cli.resolve():
        raise OSError(f"Another installation owns {command}. Existing command preserved.")
    if shell == "zsh":
        profile = (Path(zdotdir) if zdotdir else home) / ".zshrc"
    elif shell == "bash":
        profile = next((home / n for n in (".bash_profile", ".bash_login", ".profile")
                        if (home / n).exists()), home / ".bash_profile")
    else:
        print(f"Add {folder} to the PATH of your {shell} shell.")
        return command
    if profile.is_symlink() or (profile.exists() and not profile.is_file()):
        raise OSError(f"Check your shell profile {profile}. Add this line manually: {LINE}")
    with profile.open("a+", encoding="utf-8", errors="surrogateescape") as f:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if LINE not in f.read().splitlines():
            f.write("\n" + LINE + "\n")
            f.flush()
            print(f"Added the PocketTitan command folder to {profile}.")
    return command


if __name__ == "__main__":
    try:
        target = Path(__file__).resolve().parents[1] / ".venv/bin/pockettitan"
        command = install(target, Path.home(), Path(os.environ.get("SHELL") or "zsh").name,
                          os.environ.get("ZDOTDIR"))
        print(f"Installed {command}. To use it in this terminal, run:")
        print('  export PATH="$HOME/' + BIN + ':$PATH"')
    except OSError as exc:
        sys.exit(f"Could not register the command: {exc}")
