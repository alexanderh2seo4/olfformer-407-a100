#!/usr/bin/env python3
"""Master Resumable 60-Hour NVIDIA A100 Pipeline for OlfFormer-407:
  Stage 1 (~8h):  Mol3D-OdorEncoder Pretraining (107k Mayhew + 4,983x138 GS-LF + 958 Kaw + 3D Denoising)
  Stage 2 (~34h): 10-Model Deep Ensemble (5 Murcko Folds x 2 Seeds) of ESM-2 650M LoRA + Two-State 3D Pocket Cross-Attention on 46,563 M2OR Assays
  Stage 3 (~12h): 15-Model Deep Ensemble (5 Murcko Folds x 3 Seeds) of Differentiable 407-OR Boltzmann Partition Thermostat -> Human Air & Water ODT
  Stage 4+5 (~6h): Full 407x645 (+1,751) Ensemble Inference + Epistemic Uncertainty + 24-Benchmark Audit + Drop-In CalNew V4 Atlas Export!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import build_config
from data_utils import Mol3DGraphCache
from stage1_pretrain_mol3d import run_stage1
from stage2_train_olfformer407 import run_stage2
from stage3_train_boltzmann_odt import run_stage3
from stage4_export_v4_atlas import run_stage4_export


def main():
    ap = argparse.ArgumentParser(description="OlfFormer-407 66-Hour A100 Training Pipeline")
    ap.add_argument("--mode", choices=["a100_66h", "a100_60h", "smoke_test"], default="a100_66h")
    ap.add_argument("--hours", type=float, default=66.0, help="Total wall-clock budget in hours (default 66.0h)")
    ap.add_argument("--esm-3b", action="store_true", help="Use ESM-2 3B backbone (recommended on A100 80GB)")
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--cache-dir", type=str, default=None)
    args = ap.parse_args()

    t_all = time.time()
    cfg = build_config(
        mode=args.mode,
        total_hours=args.hours,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        esm_3b=args.esm_3b,
    )
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("=" * 84, flush=True)
    print(f"OlfFormer-407 Training Pipeline | mode={cfg.mode} | budget={cfg.total_hours:.1f}h", flush=True)
    print(f"  Device={cfg.device} | VRAM={cfg.vram_gb:.1f} GB | BF16={cfg.use_bf16} | Workers={cfg.num_workers}", flush=True)
    print(f"  Data={cfg.data_dir} | Out={cfg.out_dir} | Cache={cfg.cache_dir}", flush=True)
    print(f"  Stage Budgets: S1={cfg.s1_max_hours}h | S2={cfg.s2_max_hours}h | S3={cfg.s3_max_hours}h | S4+5={cfg.s4_max_hours}h", flush=True)
    print("=" * 84, flush=True)

    cache = Mol3DGraphCache(cfg.cache_dir / f"mol3d_cache_{cfg.mode}_k{cfg.mol_k_confs}.pt", k_confs=cfg.mol_k_confs, max_atoms=cfg.mol_max_atoms)

    s1_ckpt = run_stage1(cfg, cache)
    s2_ckpts = run_stage2(cfg, cache, s1_ckpt)
    rep_npz, s3_ckpts, odt_summary = run_stage3(cfg, cache, s1_ckpt, s2_ckpts)
    tar_path = run_stage4_export(cfg, rep_npz, s3_ckpts, odt_summary)

    total_min = (time.time() - t_all) / 60.0
    print("\n" + "=" * 84, flush=True)
    print(f"ALL STAGES COMPLETE in {total_min:.2f} min ({total_min/60:.2f} h)!", flush=True)
    print(f"Drop-in CalNew V4 Atlas ready: {tar_path}", flush=True)
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
