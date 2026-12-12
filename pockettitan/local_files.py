"""Small, folder-relative text operations. The caller authorizes every operation."""

from contextlib import contextmanager
import os
from pathlib import Path
import stat
import unicodedata


READ_LIMIT = 8 * 1024
WRITE_LIMIT = 32 * 1024
CREATE_EXTENSIONS = (".txt", ".md", ".csv", ".json", ".log", ".tsv")


def _parts(path: str) -> list[str]:
    # Validate the original spelling. Path normalizes away empty and "." components.
    if not isinstance(path, str) or not path:
        raise ValueError("Provide a nonempty relative file path.")
    parts = path.split("/")
    if (any(not part or part.startswith(".") for part in parts)
            or any(c in "\\:" or unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in path)):
        raise ValueError("Use a relative path with visible names and no dot components.")
    return parts


def _visible(info):
    if getattr(info, "st_flags", 0) & getattr(stat, "UF_HIDDEN", 0):
        raise ValueError("Hidden files and folders are not accessible.")


def _check_text(text: str):
    if any(c not in "\t\r\n" and unicodedata.category(c) in {"Cc", "Cs"} for c in text):
        raise ValueError("Expected UTF-8 text without binary control characters.")


def _check_file(info):
    _visible(info)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Only regular files without links are supported.")
    if info.st_size > READ_LIMIT:
        raise ValueError(f"File exceeds the {READ_LIMIT}-byte read limit.")


class Workspace:
    """Read or create UTF-8 files under an existing, user-selected macOS folder."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).absolute()
        self._identity = self.root.lstat()
        if not stat.S_ISDIR(self._identity.st_mode):
            raise ValueError("Select an existing folder, not a symbolic link.")

    @contextmanager
    def _parent(self, path: str):
        *folders, name = _parts(path)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self.root, flags)
        try:
            if not os.path.samestat(self._identity, os.fstat(fd)):
                raise ValueError("The selected folder has changed. Select it again.")
            for folder in folders:
                child = os.open(folder, flags, dir_fd=fd)
                os.close(fd)
                fd = child
                _visible(os.fstat(fd))
            yield fd, name
        finally:
            os.close(fd)

    def read_file(self, path: str) -> str:
        """Return the complete text, preserving line endings. Reject oversized files."""
        with self._parent(path) as (parent, name):
            # Avoid opening devices or pipes. Check the opened inode too in case of a race.
            before = os.stat(name, dir_fd=parent, follow_symlinks=False)
            _check_file(before)
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as source:
                opened = os.fstat(fd)
                if not os.path.samestat(before, opened):
                    raise ValueError("File changed while opening it.")
                _check_file(opened)
                data = source.read(READ_LIMIT + 1)
        if len(data) > READ_LIMIT:
            raise ValueError(f"File exceeds the {READ_LIMIT}-byte read limit.")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Expected a UTF-8 text file.") from error
        _check_text(text)
        return text

    def create_file(self, path: str, content: str) -> str:
        """Create a private file exclusively. Existing entries are never overwritten."""
        if not isinstance(content, str):
            raise ValueError("File content must be text.")
        if len(content) > WRITE_LIMIT:
            raise ValueError(f"Content exceeds the {WRITE_LIMIT}-byte write limit.")
        _check_text(content)
        if content.lstrip("\ufeff").startswith("#!"):
            raise ValueError("Creating executable scripts is not allowed.")
        data = content.encode("utf-8")
        if len(data) > WRITE_LIMIT:
            raise ValueError(f"Content exceeds the {WRITE_LIMIT}-byte write limit.")
        with self._parent(path) as (parent, name):
            if Path(name).suffix.lower() not in CREATE_EXTENSIONS:
                raise ValueError("Choose a text file extension from " + ", ".join(CREATE_EXTENSIONS) + ".")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            fd = os.open(name, flags, 0o600, dir_fd=parent)
            with os.fdopen(fd, "wb") as target:
                target.write(data)
        return f"Created {path} ({len(data)} bytes)."
