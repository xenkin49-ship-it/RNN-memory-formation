"""Shared settings for the tests."""
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


@pytest.fixture
def rules() -> dict:
    return load("analysis")


@pytest.fixture
def group_configs() -> dict[str, dict]:
    return {g: load(g) for g in ("random", "fixed20", "fixed12")}
