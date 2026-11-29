"""Load configs/base.yaml."""

import yaml

from fraud.db import ROOT


def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
