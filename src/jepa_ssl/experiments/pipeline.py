"""Stage orchestration for one experiment config.

Stages run in this order:  cache -> ssl -> probe -> finetune   (default: 'all')
                           maturation                          (run explicitly)
Each stage updates ``runs/<name>/metrics.json`` as soon as it finishes, so a crash
does not lose earlier results.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

from jepa_ssl.config import save_config
from jepa_ssl.data.cache import FeatureCache
from jepa_ssl.data.features import FeatureSpec
from jepa_ssl.data.loaders import make_loaders
from jepa_ssl.data.splits import load_metadata, make_splits
from jepa_ssl.experiments.checkpoints import build_backbone, build_jepa, ssl_final_ckpt
from jepa_ssl.experiments.maturation import run_maturation
from jepa_ssl.training.finetune import run_finetune
from jepa_ssl.training.loops import NonFiniteError
from jepa_ssl.training.pretrain import run_pretrain
from jepa_ssl.training.probe import run_linear_probe
from jepa_ssl.utils.console import banner, section
from jepa_ssl.utils.device import clear_vram
from jepa_ssl.utils.environment import snapshot
from jepa_ssl.utils.seed import set_seed

STAGES = ("cache", "ssl", "probe", "finetune", "maturation")
DEFAULT_STAGES = ("cache", "ssl", "probe", "finetune")


def resolve_stages(requested: list[str]) -> list[str]:
    """Expand 'all' and return stages in canonical order."""
    wanted = set(DEFAULT_STAGES) if "all" in requested else set(requested)
    unknown = wanted - set(STAGES)
    if unknown:
        raise ValueError(f"Unknown stages: {sorted(unknown)}")
    return [s for s in STAGES if s in wanted]


@dataclass
class _Env:
    cfg: object
    device: torch.device
    data_root: Path
    runs_root: Path
    run_dir: Path
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    cache: FeatureCache
    metrics: dict = field(default_factory=dict)

    @property
    def audio_root(self) -> Path:
        return self.data_root / "audio"

    def loaders(self, *, test_df=None, augment: bool = False, spec_aug: bool = False,
                waveform_aug: bool = False):
        return make_loaders(
            self.train_df, self.val_df, self.test_df if test_df is None else test_df,
            cfg_data=self.cfg.data, cache=self.cache, audio_root=self.audio_root,
            device=self.device, seed=self.cfg.run.seed,
            augment_train=augment, spec_aug_train=spec_aug, waveform_aug_train=waveform_aug,
        )

    def reseed(self) -> None:
        """Reset every RNG so a stage gives the same result whichever stages ran before it."""
        set_seed(int(self.cfg.run.seed), deterministic=bool(self.cfg.run.deterministic))

    def save_metrics(self) -> None:
        (self.run_dir / "metrics.json").write_text(
            json.dumps(self.metrics, indent=2, default=str), encoding="utf-8")


def _require(path: Path, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {hint}")


def _stage_cache(env: _Env) -> None:
    section("FEATURE CACHE")
    everything = pd.concat([env.train_df, env.val_df, env.test_df], ignore_index=True)
    env.metrics["cache"] = env.cache.build(everything, env.audio_root)
    env.save_metrics()


def _stage_ssl(env: _Env, force: bool) -> None:
    env.reseed()
    final = ssl_final_ckpt(env.runs_root, env.cfg)
    if final.exists() and not force:
        print(f"  Found {final}; skipping SSL pretraining (use --force to retrain).")
        return
    if env.cfg.ssl.reuse_run:
        raise FileNotFoundError(f"ssl.reuse_run={env.cfg.ssl.reuse_run!r} but {final} is missing.")
    train_loader, val_loader, _ = env.loaders(test_df=env.val_df)
    backbone = build_backbone(env.cfg)
    env.metrics["ssl"] = run_pretrain(backbone, (train_loader, val_loader), env.cfg,
                                      env.device, env.run_dir)
    env.save_metrics()


def _stage_probe(env: _Env) -> None:
    env.reseed()
    ckpt = ssl_final_ckpt(env.runs_root, env.cfg)
    _require(ckpt, "Run the ssl stage first, or set ssl.reuse_run.")
    model = build_jepa(env.cfg, env.device, ckpt)
    try:
        env.metrics["probe"] = run_linear_probe(
            model.online_encoder, env.loaders(), env.train_df, env.cfg, env.device,
            env.run_dir / "probe")
    except NonFiniteError as exc:
        print(f"  WARN probe skipped: {exc}")
        env.metrics["probe"] = {"status": "skipped", "reason": str(exc)}
    del model
    clear_vram(env.device)
    env.save_metrics()


def _stage_finetune(env: _Env) -> None:
    env.reseed()
    f = env.cfg.finetune
    ckpt = ssl_final_ckpt(env.runs_root, env.cfg)
    _require(ckpt, "Run the ssl stage first, or set ssl.reuse_run.")

    head_init = None
    if f.lp_init:
        lp_path = env.run_dir / "probe" / "lp_best.pth"
        _require(lp_path, "finetune.lp_init=true needs the probe stage in this run "
                          "(add 'probe' to --stages).")
        state = torch.load(lp_path, map_location="cpu", weights_only=True)
        head_init = {"fc.weight": state["fc.weight"], "fc.bias": state["fc.bias"]}

    model = build_jepa(env.cfg, env.device, ckpt)
    try:
        env.metrics["finetune"] = run_finetune(
            model.online_encoder,
            env.loaders(augment=True, spec_aug=f.spec_aug, waveform_aug=f.waveform_aug),
            env.train_df, env.cfg, env.device, env.run_dir / "finetune", head_init=head_init)
    except NonFiniteError as exc:
        print(f"  WARN finetune skipped: {exc}")
        env.metrics["finetune"] = {"status": "skipped", "reason": str(exc)}
    del model
    clear_vram(env.device)
    env.save_metrics()


def _stage_maturation(env: _Env) -> None:
    env.reseed()
    rows = run_maturation(env.cfg, runs_root=env.runs_root, loaders=env.loaders(),
                          train_df=env.train_df, device=env.device,
                          out_dir=env.run_dir / "maturation")
    env.metrics["maturation"] = rows
    env.save_metrics()


def run_pipeline(cfg, stages: list[str], *, data_root: str | Path, runs_root: str | Path,
                 device: torch.device, force: bool = False) -> dict:
    run_dir = Path(runs_root) / cfg.run.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config_resolved.yaml")
    set_seed(int(cfg.run.seed), deterministic=bool(cfg.run.deterministic))

    data_root = Path(data_root)
    df = load_metadata(data_root)
    train_df, val_df, test_df = make_splits(df, cfg.data)
    spec = FeatureSpec.from_config(cfg.data)

    env = _Env(cfg=cfg, device=device, data_root=data_root, runs_root=Path(runs_root),
               run_dir=run_dir, train_df=train_df, val_df=val_df, test_df=test_df,
               cache=FeatureCache(cfg.data.cache_dir, spec))
    env.metrics = json.loads((run_dir / "metrics.json").read_text()) \
        if (run_dir / "metrics.json").exists() else {}

    (run_dir / "environment.json").write_text(json.dumps(snapshot(), indent=2), encoding="utf-8")
    banner(f"RUN  {cfg.run.name}   stages: {', '.join(stages)}")
    print(f"  Train {len(train_df)}  |  Val {len(val_df)}  |  Test {len(test_df)}")

    if "cache" in stages:
        _stage_cache(env)
    if "ssl" in stages:
        section("SSL PRETRAINING")
        _stage_ssl(env, force)
    if "probe" in stages:
        _stage_probe(env)
    if "finetune" in stages:
        _stage_finetune(env)
    if "maturation" in stages:
        section("ABLATION C: MATURATION CURVE")
        _stage_maturation(env)

    print(f"\n  Metrics -> {run_dir / 'metrics.json'}")
    return env.metrics
