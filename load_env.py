"""Load API keys from .env file or keys.json into environment."""

import json
import os
from pathlib import Path


def load_env():
    """Load API keys into os.environ. Checks .env first, then keys.json."""
    # Try .env file in project dir
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip())
        return

    # Fallback: keys.json from self_modelling_steering
    keys_path = Path("/workspace/self_modelling_steering/keys.json")
    if keys_path.exists():
        keys = json.loads(keys_path.read_text())
        for key, val in keys.items():
            os.environ.setdefault(key, val)


# Auto-load on import
load_env()
