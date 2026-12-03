from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-(.*?))?\}")


def _resolve_env_vars(value: Any) -> Any:
    """Expand ${VAR_NAME} / ${VAR_NAME:-default} in config values using environment variables."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name, _, default = match.groups()
            return os.environ.get(var_name, default if default is not None else "")

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


class ConfigService:
    def __init__(self, config_path: str = "config.yaml") -> None:
        self._config_path = Path(config_path)
        self._cache: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        if self._cache is None:
            with self._config_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f)
            self._cache = _resolve_env_vars(raw)
        return self._cache
