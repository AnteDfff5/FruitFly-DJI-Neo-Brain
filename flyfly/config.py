"""Load settings.toml (all tunable numbers)."""
import os
import tomllib

DEFAULT = os.path.join(os.path.dirname(__file__), "..", "settings.toml")


def load(path=None):
    with open(path or DEFAULT, "rb") as f:
        return tomllib.load(f)
