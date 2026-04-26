import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.config import load_config


def test_load_default_config_has_engineering_sections():
    config = load_config()

    assert config.model.dim == 32
    assert config.optimizer.name == "adamw"
    assert config.scheduler.name == "warmup_cosine"
    assert config.trainer.steps > 0
    assert config.paths.output_dir == "runs/default"


def test_load_config_accepts_dotlist_overrides():
    config = load_config(["optimizer.name=lion", "trainer.steps=3", "paths.output_dir=runs/test"])

    assert config.optimizer.name == "lion"
    assert config.trainer.steps == 3
    assert config.paths.output_dir == "runs/test"
