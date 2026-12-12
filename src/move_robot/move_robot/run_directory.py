"""Allocate a fresh directory for one launch's aligned recordings and exports."""

from pathlib import Path
import tempfile


def prepare_run_directory(requested):
    path = Path(requested).expanduser().resolve()
    try:
        path.mkdir(parents=True, exist_ok=False)
        return path
    except FileExistsError:
        if not path.is_dir():
            raise NotADirectoryError(f"Run output path is not a directory: {path}")
        return Path(tempfile.mkdtemp(prefix="run_", dir=path))
