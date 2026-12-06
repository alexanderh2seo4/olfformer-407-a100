"""Stage 1 (~8h on A100): Multi-Task 3D Molecular Odorant Foundation Pretraining (Mol3DOdorEncoder).
Jointly trains an E(3)-Invariant 3D Multi-Conformer Graph Transformer on:
  1. Mayhew 2022 PNAS Odorability / Transport Probability (up to 35k diverse molecules)
  2. GoodScents + Leffingwell 4,983 Molecules x 138 Odor Percept Descriptors
  3. Experimental Henry's Law log10(Kaw) Air-to-Water Partitioning (958 molecules)
  4. Uni-Mol Style 3D Interatomic Distance Denoising (self-supervised across all molecules)
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from config import TrainConfig
from data_utils import Mol3DGraphCache, collate_mol_graphs, make_scaffold_folds
from models import Mol3DOdorEncoder


class MultiTaskMolDataset(Dataset):
    def __init__(self, records: List[Dict], cache: Mol3DGraphCache):
        self.records = [r for r in records if cache.get(r["smiles"]) is not None]
        self.cache = cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        return {
            "graph": self.cache.get(r["smiles"]),
            "odor_y": r["odor_y"],
            "has_odor": r["has_odor"],
            "percept_y": r["percept_y"],
            "has_percept": r["has_percept"],
            "kaw_y": r["kaw_y"],
            "has_kaw": r["has_kaw"],
            "keller_y": r["keller_y"],
            "has_keller": r["has_keller"],
        }


def collate_pretrain(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    mol_b = collate_mol_graphs([b["graph"] for b in batch])
    mol_b["odor_y"] = torch.tensor([b["odor_y"] for b in batch], dtype=torch.float32)
    mol_b["has_odor"] = torch.tensor([b["has_odor"] for b in batch], dtype=torch.float32)
    mol_b["percept_y"] = torch.tensor(np.stack([b["percept_y"] for b in batch]), dtype=torch.float32)
    mol_b["has_percept"] = torch.tensor([b["has_percept"] for b in batch], dtype=torch.float32)
    mol_b["kaw_y"] = torch.tensor([b["kaw_y"] for b in batch], dtype=torch.float32)
    mol_b["has_kaw"] = torch.tensor([b["has_kaw"] for b in batch], dtype=torch.float32)
    mol_b["keller_y"] = torch.tensor(np.stack([b["keller_y"] for b in batch]), dtype=torch.float32)
    mol_b["has_keller"] = torch.tensor([b["has_keller"] for b in batch], dtype=torch.float32)
    return mol_b


def build_stage1_records(cfg: TrainConfig) -> Tuple[List[Dict], List[str]]:
    gs = pd.read_parquet(cfg.data_dir / "gs_lf_4983_percepts.parquet")
    qt = pd.read_parquet(cfg.data_dir / "thresholds_master_1861.parquet")
    mh = pd.read_parquet(cfg.data_dir / "mayhew_107k_odorability.parquet")
    at = pd.read_parquet(cfg.data_dir / "atlas_645_odorants_v3.parquet")
    m2 = pd.read_parquet(cfg.data_dir / "m2or_clean_46k.parquet")
    if cfg.mode == "smoke_test":
        gs = gs.head(300)
        qt = qt.head(300)
        m2 = m2.head(500)

    percept_cols = [c for c in gs.columns if c != "smiles"]
    assert len(percept_cols) == 138, f"Expected 138 GS-LF percepts, got {len(percept_cols)}"

    # Stratified subsample of Mayhew 107k (balanced across odor probability deciles!)
    rng = np.random.default_rng(42)
    if len(mh) > cfg.s1_mayhew_cap:
        mh_bins = pd.qcut(mh["odor_prob"].rank(method="first"), q=10, labels=False)
        per_bin = cfg.s1_mayhew_cap // 10
        sampled = []
        for b in range(10):
            sub = mh[mh_bins == b]
            take = min(len(sub), per_bin)
            sampled.append(sub.sample(n=take, random_state=42 + b))
        mh = pd.concat(sampled, ignore_index=True)

    # Merge unique SMILES -> multi-task targets
    rec_map: Dict[str, Dict] = {}
    zero_p = np.zeros(138, dtype=np.float32)

    def ensure_rec(smi: str) -> Dict:
        r = rec_map.get(smi)
        if r is None:
            r = {
                "smiles": smi,
                "odor_y": 0.0, "has_odor": 0.0,
                "percept_y": zero_p.copy(), "has_percept": 0.0,
                "kaw_y": 0.0, "has_kaw": 0.0,
                "keller_y": np.zeros(2, dtype=np.float32), "has_keller": 0.0,
            }
            rec_map[smi] = r
        return r

    for _, row in mh.iterrows():
        s = str(row["smiles"])
        if s:
            r = ensure_rec(s)
            r["odor_y"] = float(row["odor_prob"])
            r["has_odor"] = 1.0

    for _, row in gs.iterrows():
        s = str(row["smiles"])
        if s:
            r = ensure_rec(s)
            r["percept_y"] = row[percept_cols].values.astype(np.float32)
            r["has_percept"] = 1.0
            if r["has_odor"] == 0.0:
                r["odor_y"] = 0.95
                r["has_odor"] = 1.0

    for _, row in qt.iterrows():
        s = str(row["SMILES"])
        if s:
            r = ensure_rec(s)
            if pd.notna(row.get("Exp_Log10_Kaw")):
                r["kaw_y"] = float(row["Exp_Log10_Kaw"])
                r["has_kaw"] = 1.0

    kel_p = cfg.data_dir / "keller_2016_intensity_480.parquet"
    if kel_p.exists():
        kel_df = pd.read_parquet(kel_p)
        for _, row in kel_df.iterrows():
            s = str(row["smiles"])
            if s:
                r = ensure_rec(s)
                r["keller_y"] = np.array([float(row["intensity_norm"]), float(row["pleasantness_norm"])], dtype=np.float32)
                r["has_keller"] = 1.0

    # Also ensure ALL 645 Atlas + 596 M2OR odorants are included in 3D denoising & cache!
    for s in list(at["smiles"].dropna().unique()) + list(m2["smiles"].dropna().unique()):
        if isinstance(s, str) and s:
            ensure_rec(s)

    records = list(rec_map.values())
    all_smiles = [r["smiles"] for r in records]
    return records, all_smiles


def run_stage1(cfg: TrainConfig, cache: Mol3DGraphCache) -> Path:
    ckpt_best = cfg.out_dir / "checkpoints" / "stage1" / "mol3d_pretrained_best.pt"
    done_flag = cfg.out_dir / "checkpoints" / "stage1" / "STAGE1_DONE.json"
    if done_flag.exists() and ckpt_best.exists():
        print(f"[Stage 1] Already complete -> {ckpt_best} (skipping on resume)", flush=True)
        return ckpt_best

    t0 = time.time()
    print("\n" + "=" * 80, flush=True)
    print(f"[Stage 1] Mol3D-OdorEncoder Foundation Pretraining (max {cfg.s1_max_hours:.1f}h, {cfg.s1_epochs} epochs)", flush=True)
    print("=" * 80, flush=True)

    records, all_smiles = build_stage1_records(cfg)
    cache.ensure_smiles(all_smiles, num_workers=cfg.featurize_workers)

    # Strict 10% Murcko-scaffold validation split
    valid_recs = [r for r in records if cache.get(r["smiles"]) is not None]
    folds = make_scaffold_folds([r["smiles"] for r in valid_recs], n_folds=10, seed=42)
    tr_recs = [r for r, f in zip(valid_recs, folds) if f != 0]
    va_recs = [r for r, f in zip(valid_recs, folds) if f == 0]
    print(f"  Stage 1 Molecules: train={len(tr_recs):,}, scaffold-val={len(va_recs):,}", flush=True)

    tr_loader = DataLoader(
        MultiTaskMolDataset(tr_recs, cache),
        batch_size=cfg.s1_batch_size, shuffle=True, num_workers=0, collate_fn=collate_pretrain, drop_last=False,
    )
    va_loader = DataLoader(
        MultiTaskMolDataset(va_recs, cache),
        batch_size=cfg.s1_batch_size, shuffle=False, num_workers=0, collate_fn=collate_pretrain,
    )

    device = torch.device(cfg.device)
    model = Mol3DOdorEncoder(
        d_model=cfg.mol_d_model, n_layers=cfg.mol_n_layers, n_heads=cfg.mol_n_heads, dropout=0.10
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Mol3DOdorEncoder parameters: {n_params / 1e6:.2f}M on {device} (bf16={cfg.use_bf16})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.s1_lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.s1_epochs), eta_min=1e-5)

    # Resume mid-stage checkpoint if interrupted on spot A100
    ckpt_last = cfg.out_dir / "checkpoints" / "stage1" / "mol3d_last.pt"
    start_ep = 1
    best_score = -1e9
    history = []
    if ckpt_last.exists():
        st = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = st["epoch"] + 1
        best_score = st.get("best_score", -1e9)
        history = st.get("history", [])
        print(f"  Resuming Stage 1 from epoch {start_ep} (best_score={best_score:.4f})", flush=True)

    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and cfg.device == "cuda") else torch.float32
    use_amp = cfg.use_bf16 and cfg.device == "cuda"

    for ep in range(start_ep, cfg.s1_epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum, n_steps = 0.0, 0
        for batch in tr_loader:
            for k in batch:
                batch[k] = batch[k].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                out = model.forward_pretrain(
                    batch["atom_f"], batch["dist"], batch["bond"], batch["mask"], batch["g_vec"], dist_noise_std=0.18
                )
                # 1. Mayhew odorability BCE (soft labels in [0,1])
                m_od = batch["has_odor"]
                loss_od = (F.binary_cross_entropy_with_logits(out["odor_logit"], batch["odor_y"], reduction="none") * m_od).sum() / m_od.sum().clamp(min=1.0)
                # 2. GoodScents/Leffingwell 138-note multi-label BCE (positive class upweighted 4x for sparse notes!)
                m_pr = batch["has_percept"]
                pos_w = torch.full((138,), 4.0, device=device)
                bce_pr = F.binary_cross_entropy_with_logits(out["percept_logits"], batch["percept_y"], pos_weight=pos_w, reduction="none").mean(dim=-1)
                loss_pr = (bce_pr * m_pr).sum() / m_pr.sum().clamp(min=1.0)
                # 3. Henry's Law log10(Kaw) Huber loss
                m_kw = batch["has_kaw"]
                loss_kw = (F.smooth_l1_loss(out["kaw_pred"], batch["kaw_y"], reduction="none") * m_kw).sum() / m_kw.sum().clamp(min=1.0)
                # 4. Keller 2016 human perceived intensity & pleasantness loss
                m_kl = batch["has_keller"]
                loss_kl = (F.smooth_l1_loss(out["keller_pred"], batch["keller_y"], reduction="none").mean(dim=-1) * m_kl).sum() / m_kl.sum().clamp(min=1.0)
                # 5. 3D Distance Denoising loss over valid atom pairs
                pmask = (batch["mask"].unsqueeze(2) & batch["mask"].unsqueeze(1)).float()
                loss_dn = (F.smooth_l1_loss(out["dist_pred"], batch["dist"], reduction="none") * pmask).sum() / pmask.sum().clamp(min=1.0)

                loss = 1.0 * loss_od + 2.5 * loss_pr + 1.2 * loss_kw + 1.0 * loss_kl + 0.5 * loss_dn

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_steps += 1
        sched.step()

        # Scaffold Validation Evaluation
        model.eval()
        pr_y_all, pr_p_all = [], []
        kw_y_all, kw_p_all = [], []
        od_y_all, od_p_all = [], []
        with torch.no_grad():
            for batch in va_loader:
                for k in batch:
                    batch[k] = batch[k].to(device, non_blocking=True)
                with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_pretrain(
                        batch["atom_f"], batch["dist"], batch["bond"], batch["mask"], batch["g_vec"], dist_noise_std=0.0
                    )
                m_pr = batch["has_percept"] > 0.5
                if m_pr.any():
                    pr_y_all.append(batch["percept_y"][m_pr].cpu().numpy())
                    pr_p_all.append(torch.sigmoid(out["percept_logits"][m_pr]).float().cpu().numpy())
                m_kw = batch["has_kaw"] > 0.5
                if m_kw.any():
                    kw_y_all.append(batch["kaw_y"][m_kw].cpu().numpy())
                    kw_p_all.append(out["kaw_pred"][m_kw].float().cpu().numpy())
                m_od = batch["has_odor"] > 0.5
                if m_od.any():
                    od_y_all.append((batch["odor_y"][m_od] >= 0.5).float().cpu().numpy())
                    od_p_all.append(torch.sigmoid(out["odor_logit"][m_od]).float().cpu().numpy())

        percept_aucs = []
        if pr_y_all:
            py = np.vstack(pr_y_all)
            pp = np.vstack(pr_p_all)
            for c in range(py.shape[1]):
                if py[:, c].sum() >= 3 and (len(py) - py[:, c].sum()) >= 3:
                    percept_aucs.append(float(roc_auc_score(py[:, c], pp[:, c])))
        mean_pr_auc = float(np.mean(percept_aucs)) if percept_aucs else 0.5

        kaw_mae = 2.0
        kaw_r = 0.0
        if kw_y_all:
            ky = np.concatenate(kw_y_all)
            kp = np.concatenate(kw_p_all)
            kaw_mae = float(np.mean(np.abs(ky - kp)))
            if len(ky) >= 5 and np.std(kp) > 1e-6:
                kaw_r = float(np.corrcoef(ky, kp)[0, 1])

        od_auc = 0.5
        if od_y_all:
            oy = np.concatenate(od_y_all)
            op = np.concatenate(od_p_all)
            if len(np.unique(oy)) == 2:
                od_auc = float(roc_auc_score(oy, op))

        val_score = mean_pr_auc + 0.35 * od_auc + 0.35 * max(0.0, kaw_r)
        rec_ep = {
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(1, n_steps), 4),
            "val_percept_138_auroc": round(mean_pr_auc, 4),
            "val_odorability_auroc": round(od_auc, 4),
            "val_kaw_r": round(kaw_r, 4),
            "val_kaw_mae": round(kaw_mae, 3),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec_ep)
        print(
            f"  [S1 Ep {ep:02d}/{cfg.s1_epochs}] loss={rec_ep['train_loss']:.4f} | "
            f"GS-LF 138-AUROC={mean_pr_auc:.4f} | OdorAUROC={od_auc:.4f} | "
            f"Kaw r={kaw_r:.3f} (MAE={kaw_mae:.2f}) | {rec_ep['sec']:.1f}s",
            flush=True,
        )

        # Atomic save last + best
        state = {"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best_score": max(best_score, val_score), "history": history}
        tmp_l = ckpt_last.with_suffix(".tmp.pt")
        torch.save(state, tmp_l)
        os.replace(tmp_l, ckpt_last)
        if val_score > best_score:
            best_score = val_score
            tmp_b = ckpt_best.with_suffix(".tmp.pt")
            torch.save({"model": model.state_dict(), "metrics": rec_ep, "cfg": {"d_model": cfg.mol_d_model, "n_layers": cfg.mol_n_layers, "n_heads": cfg.mol_n_heads}}, tmp_b)
            os.replace(tmp_b, ckpt_best)

        if (time.time() - t0) / 3600.0 >= cfg.s1_max_hours:
            print(f"  [Stage 1] Reached wall-clock budget ({cfg.s1_max_hours:.2f}h) -> stopping cleanly.", flush=True)
            break

    done_flag.write_text(json.dumps({"best_score": round(best_score, 4), "elapsed_min": round((time.time() - t0) / 60.0, 2), "history": history}, indent=2), encoding="utf-8")
    return ckpt_best
