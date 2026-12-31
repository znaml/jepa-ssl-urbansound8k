from pathlib import Path

import pytest

from jepa_ssl.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_all_configs_load_and_validate():
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        cfg = load_config(path)
        assert cfg.run.name


def test_base_inheritance_applies():
    cfg = load_config(CONFIG_DIR / "ablA_pretrained_mask035.yaml")
    assert cfg.model.mask_ratio == 0.35
    assert cfg.data.batch_size == 20  # inherited from base.yaml


def test_dotted_overrides_apply():
    cfg = load_config(CONFIG_DIR / "exp1_pretrained_mask065.yaml", ["ssl.epochs=2"])
    assert cfg.ssl.epochs == 2


def test_overlapping_folds_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        load_config(CONFIG_DIR / "exp1_pretrained_mask065.yaml", ["data.val_fold=1"])


def test_invalid_init_is_rejected():
    with pytest.raises(ValueError, match="model.init"):
        load_config(CONFIG_DIR / "exp1_pretrained_mask065.yaml", ["model.init=xavier"])
