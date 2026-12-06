"""Configuration, 60-Hour A100 Time Budget Allocator, and Hardware Auto-Tuning for OlfFormer-407."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import torch


@dataclass
class TrainConfig:
    mode: str = "a100_66h"          # "a100_66h" (alias "a100_60h") | "smoke_test"
    total_hours: float = 66.0
    data_dir: Path = Path(os.environ.get("OLF_DATA_DIR", "/workspace/data_bundle"))
    out_dir: Path = Path(os.environ.get("OLF_OUT_DIR", "/workspace/outputs"))
    cache_dir: Path = Path(os.environ.get("OLF_CACHE_DIR", "/workspace/cache"))

    # Hardware & precision
    device: str = "cuda"
    use_bf16: bool = True
    num_workers: int = 8
    featurize_workers: int = 8
    vram_gb: float = 80.0

    # Stage 1 (~8.5h on A100): Mol3D-OdorEncoder Pretraining (40k Mayhew + 4,983x138 GS-LF + 958 Kaw + 480 Keller)
    mol_d_model: int = 384
    mol_n_layers: int = 12
    mol_n_heads: int = 8
    mol_k_confs: int = 4
    mol_max_atoms: int = 48
    s1_epochs: int = 50
    s1_batch_size: int = 192
    s1_lr: float = 3e-4
    s1_max_hours: float = 8.5
    s1_mayhew_cap: int = 40000

    # Stage 2 (~37.5h on A100): OlfFormer-407 (ESM-2 650M LoRA + Two-State 3D Pocket Cross-Attention)
    esm_model_name: str = "facebook/esm2_t33_650M_UR50D"
    use_surrogate_esm: bool = False
    esm_lora_layers: int = 16       # Top-16 transformer blocks of ESM-2 650M with LoRA (optional --esm-3b for 80GB)
    esm_lora_r: int = 32
    esm_lora_alpha: float = 64.0
    pocket_d_model: int = 384
    pocket_n_layers: int = 4
    cross_n_layers: int = 4
    s2_n_folds: int = 5
    s2_seeds: tuple = (42, 137)     # 5 folds x 2 seeds = 10 full ESM-2 LoRA models!
    s2_epochs: int = 20
    s2_batch_size: int = 64
    s2_grad_accum: int = 2
    s2_lr_head: float = 2.5e-4
    s2_lr_lora: float = 8e-5
    s2_max_hours: float = 37.5
    s2_physics_drop_prob: float = 0.35

    # Stage 3 (~13.5h on A100): Differentiable 407-OR Boltzmann ODT Thermostat
    s3_n_folds: int = 5
    s3_seeds: tuple = (42, 137, 2026)  # 5 folds x 3 seeds = 15 models!
    s3_epochs: int = 260
    s3_batch_size: int = 64
    s3_lr: float = 4e-4
    s3_max_hours: float = 13.5

    # Stage 4+5 (~6.5h on A100): Full-Repertoire Ensemble Inference, 138x138 Formulair Matrix & Drop-In CalNew Export
    s4_batch_size: int = 256
    s4_max_hours: float = 6.5

    def ensure_dirs(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("checkpoints/stage1", "checkpoints/stage2", "checkpoints/stage3", "figures", "v4_dropin"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)


def build_config(
    mode: str = "a100_66h",
    total_hours: float = 66.0,
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    esm_3b: bool = False,
) -> TrainConfig:
    if mode == "a100_60h":
        mode = "a100_66h"
    cfg = TrainConfig(mode=mode, total_hours=total_hours)
    if esm_3b:
        cfg.esm_model_name = "facebook/esm2_t36_3B_UR50D"
        cfg.esm_lora_layers = 12
        cfg.esm_lora_r = 32
    if data_dir is not None:
        cfg.data_dir = Path(data_dir)
    if out_dir is not None:
        cfg.out_dir = Path(out_dir)
    if cache_dir is not None:
        cfg.cache_dir = Path(cache_dir)

    # Detect accelerator & VRAM automatically
    if torch.cuda.is_available():
        cfg.device = "cuda"
        props = torch.cuda.get_device_properties(0)
        cfg.vram_gb = props.total_memory / (1024 ** 3)
        cfg.use_bf16 = torch.cuda.is_bf16_supported()
        cfg.num_workers = min(8, os.cpu_count() or 4)
        # Auto-tune batch size for A100 40GB vs A100 80GB vs smaller GPUs
        if cfg.vram_gb >= 70.0:
            cfg.s1_batch_size = 256
            cfg.s2_batch_size = 64
            cfg.s2_grad_accum = 2
        elif cfg.vram_gb >= 35.0:
            cfg.s1_batch_size = 160
            cfg.s2_batch_size = 32
            cfg.s2_grad_accum = 4
        else:
            cfg.s1_batch_size = 96
            cfg.s2_batch_size = 16
            cfg.s2_grad_accum = 8
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        cfg.device = "mps"
        cfg.use_bf16 = False
        cfg.num_workers = 0
        cfg.vram_gb = 24.0
    else:
        cfg.device = "cpu"
        cfg.use_bf16 = False
        cfg.num_workers = 0
        cfg.vram_gb = 16.0

    cfg.featurize_workers = min(8, os.cpu_count() or 4)
    # Scale time budgets cleanly if custom --hours specified (baseline = 66.0h!)
    if mode == "a100_66h":
        scale = max(total_hours, 1.0) / 66.0
        cfg.s1_max_hours = round(8.5 * scale, 2)
        cfg.s2_max_hours = round(37.5 * scale, 2)
        cfg.s3_max_hours = round(13.5 * scale, 2)
        cfg.s4_max_hours = round(6.5 * scale, 2)
        if esm_3b:
            cfg.s2_batch_size = min(cfg.s2_batch_size, 32 if cfg.vram_gb >= 70.0 else 16)
            cfg.s2_grad_accum = max(cfg.s2_grad_accum, 4 if cfg.vram_gb >= 70.0 else 8)
    elif mode == "smoke_test":
        # Fast 1-2 minute end-to-end verification preset (exercises EVERY stage & export!)
        cfg.mol_d_model = 96
        cfg.mol_n_layers = 2
        cfg.mol_n_heads = 4
        cfg.mol_k_confs = 1
        cfg.s1_epochs = 2
        cfg.s1_batch_size = 64
        cfg.s1_mayhew_cap = 350
        cfg.s1_max_hours = 0.2

        cfg.use_surrogate_esm = True
        cfg.pocket_d_model = 96
        cfg.pocket_n_layers = 2
        cfg.cross_n_layers = 2
        cfg.s2_n_folds = 2
        cfg.s2_seeds = (42,)
        cfg.s2_epochs = 2
        cfg.s2_batch_size = 48
        cfg.s2_grad_accum = 1
        cfg.s2_max_hours = 0.25

        cfg.s3_n_folds = 3
        cfg.s3_seeds = (42,)
        cfg.s3_epochs = 12
        cfg.s3_batch_size = 64
        cfg.s3_max_hours = 0.15
        cfg.s4_batch_size = 128

    cfg.ensure_dirs()
    return cfg
