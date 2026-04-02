"""Utilities for resolving repo-relative paths robustly."""

from pathlib import Path
from typing import Union


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(path_like: Union[str, Path]) -> Path:
    """Resolve a path against the current working directory, then project root.

    Resolution order:
    1. Absolute path is returned as-is.
    2. Existing relative path under the current working directory.
    3. Relative path under the repository root.
    4. Fallback to repository-root-relative path even if it does not yet exist.
    """
    path = Path(path_like)
    if path.is_absolute():
        return path

    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()

    project_candidate = PROJECT_ROOT / path
    if project_candidate.exists():
        return project_candidate.resolve()

    return project_candidate.resolve()
