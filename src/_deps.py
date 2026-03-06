"""Dependency helpers for graceful startup and local monorepo execution."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_distressed_credit_env_importable() -> None:
    """Ensure ``distressed_credit_env`` can be imported.

    Supports both:
    - Standard installs (`pip install -e distressed_credit_env`)
    - Local monorepo execution from `distressed-credit-posttraining/`
    """
    try:
        import distressed_credit_env  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        repo_root = Path(__file__).resolve().parents[2]
        local_env_pkg = repo_root / "distressed_credit_env" / "__init__.py"
        if local_env_pkg.exists():
            root_str = str(repo_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            try:
                import distressed_credit_env  # noqa: F401
                return
            except ModuleNotFoundError:
                pass

        raise ModuleNotFoundError(
            "Missing dependency 'distressed_credit_env'. Install from repository root:\n"
            "  pip install -e ./distressed_credit_env\n"
            "  pip install -e ./distressed-credit-posttraining"
        ) from exc
