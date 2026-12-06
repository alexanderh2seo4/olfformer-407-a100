"""Stage 2 (~34h on A100): 5-Fold Murcko-Scaffold x 2-Seed = 10-Model Deep Ensemble of OlfFormer-407.
Fine-tunes ESM-2 650M LoRA (top-16 layers) + Pretrained Mol3D-OdorEncoder + Two-State 3D Orthosteric
Pocket Graph Cross-Attention + Gated Physics Residual across ALL 46,563 M2OR assays (27,687 Human +
18,876 Mouse + 1,739 Site-Directed Mutants + 653 quantitative pEC50 curves) + 262,515 Two-State Physics
Polarity & Binding Free Energy Priors!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import TrainConfig
from data_utils import (
    Mol3DGraphCache,
    TwoStatePocketStore,
    collate_mol_graphs,
    collate_pockets,
    make_scaffold_folds,
)
from models import ESM2LoRAEncoder, Mol3DOdorEncoder, OlfFormer407, PHYSICS_PRIOR_DIM


def build_physics_lookup(cfg: TrainConfig) -> Dict[Tuple[str, str], np.ndarray]:
    """Build O(1) lookup (atlas_gene, ik14) -> 10-dim Two-State Campaign-90 Physics vector."""
    mat = pd.read_parquet(cfg.data_dir / "atlas_262k_physics_priors.parquet")
    mat["ik14"] = mat["inchikey"].astype(str).str[:14]
    lookup: Dict[Tuple[str, str], np.ndarray] = {}
    for row in mat.itertuples(index=False):
        def sv(x, scale=1.0, clip=15.0):
            if x is None or (isinstance(x, float) and not math.isfinite(x)):
                return 0.0
            return float(np.clip(float(x), -clip, clip)) / scale

        vec = np.array([
            1.0,
            sv(row.dg_act, 10.0),
            sv(row.dg_inact, 10.0),
            sv(row.ddg_act_rel, 3.0, 6.0),
            sv(row.act_dist_A, 10.0, 15.0),
            sv(row.inact_dist_A, 10.0, 15.0),
            sv(row.G_ago_core, 10.0),
            sv(row.G_ant_core, 10.0),
            sv(row.G_c90_potency, 10.0),
            sv(row.ago_selectivity_score, 4.0, 8.0),
        ], dtype=np.float32)
        lookup[(str(row.gene), str(row.ik14))] = vec
    return lookup


class M2ORPairDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cache: Mol3DGraphCache,
        pockets: TwoStatePocketStore,
        phys_lookup: Dict[Tuple[str, str], np.ndarray],
    ):
        self.rows = []
        self.cache = cache
        self.pockets = pockets
        self.phys_lookup = phys_lookup
        zero_phys = np.zeros(PHYSICS_PRIOR_DIM, dtype=np.float32)

        for r in df.itertuples(index=False):
            smi = str(r.smiles)
            if cache.get(smi) is None:
                continue
            gene = str(r.atlas_gene) if pd.notna(r.atlas_gene) else ""
            ik14 = str(r.ik14) if pd.notna(r.ik14) else ""
            pv = phys_lookup.get((gene, ik14), zero_phys)
            mut = str(r.mutation) if pd.notna(r.mutation) else ""
            has_ec = 1.0 if (pd.notna(r.pec50) and math.isfinite(float(r.pec50))) else 0.0
            ec_val = float(r.pec50) if has_ec > 0.5 else 0.0
            # Effective dG target: convert pEC50 -> -1.364 * pEC50 when available, else use physics dg_act when available
            if has_ec > 0.5:
                dg_tgt, has_dg = -1.3642 * ec_val, 1.0
            elif pv[0] > 0.5:
                dg_tgt, has_dg = float(pv[1] * 10.0), 0.5
            else:
                dg_tgt, has_dg = 0.0, 0.0

            # Two-state polarity target (<0 agonist, >0 antagonist) from physics prior + M2OR activation
            if pv[0] > 0.5:
                pol_tgt, has_pol = float(pv[3] * 3.0), 0.6
            elif int(r.responsive) == 1:
                pol_tgt, has_pol = -0.65, 0.4
            else:
                pol_tgt, has_pol = 0.0, 0.0

            # Upweight human OR assays + high-quality EC50 + mutant assays!
            w = float(r.sample_weight) if (pd.notna(r.sample_weight) and float(r.sample_weight) > 0) else 1.0
            w = float(np.clip(w, 0.5, 10.0))
            if int(r.is_human) == 1:
                w *= 1.5
            if int(r.is_mutant) == 1:
                w *= 1.35

            self.rows.append({
                "smiles": smi,
                "seq": str(r.sequence),
                "atlas_gene": gene,
                "mutation": mut,
                "phys_vec": pv,
                "y": float(r.responsive),
                "pec50": ec_val,
                "has_ec": has_ec,
                "dg_tgt": dg_tgt,
                "has_dg": has_dg,
                "pol_tgt": pol_tgt,
                "has_pol": has_pol,
                "weight": w,
                "is_human": int(r.is_human),
                "row_idx": int(r.orig_idx),
            })

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        return {
            "graph": self.cache.get(r["smiles"]),
            "seq": r["seq"],
            "pocket": self.pockets.get_pocket_tensors(r["atlas_gene"], r["mutation"]),
            "phys_vec": r["phys_vec"],
            "y": r["y"],
            "pec50": r["pec50"],
            "has_ec": r["has_ec"],
            "dg_tgt": r["dg_tgt"],
            "has_dg": r["has_dg"],
            "pol_tgt": r["pol_tgt"],
            "has_pol": r["has_pol"],
            "weight": r["weight"],
            "is_human": r["is_human"],
            "row_idx": r["row_idx"],
        }


def collate_m2or(batch: List[Dict]) -> Dict:
    return {
        "mol": collate_mol_graphs([b["graph"] for b in batch]),
        "seqs": [b["seq"] for b in batch],
        "pocket": collate_pockets([b["pocket"] for b in batch]),
        "phys_vec": torch.tensor(np.stack([b["phys_vec"] for b in batch]), dtype=torch.float32),
        "y": torch.tensor([b["y"] for b in batch], dtype=torch.float32),
        "pec50": torch.tensor([b["pec50"] for b in batch], dtype=torch.float32),
        "has_ec": torch.tensor([b["has_ec"] for b in batch], dtype=torch.float32),
        "dg_tgt": torch.tensor([b["dg_tgt"] for b in batch], dtype=torch.float32),
        "has_dg": torch.tensor([b["has_dg"] for b in batch], dtype=torch.float32),
        "pol_tgt": torch.tensor([b["pol_tgt"] for b in batch], dtype=torch.float32),
        "has_pol": torch.tensor([b["has_pol"] for b in batch], dtype=torch.float32),
        "weight": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
        "is_human": torch.tensor([b["is_human"] for b in batch], dtype=torch.long),
        "row_idx": torch.tensor([b["row_idx"] for b in batch], dtype=torch.long),
    }


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1.0 - pt) ** gamma) * bce
    return (focal * weights).sum() / weights.sum().clamp(min=1.0)


def pairwise_ranking_loss(logits: torch.Tensor, targets: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    pos = logits[targets > 0.5]
    neg = logits[targets <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return logits.new_tensor(0.0)
    diff = neg.unsqueeze(0) - pos.unsqueeze(1) + margin  # (N_pos, N_neg)
    return F.softplus(diff).mean()


def evaluate_fold(model: OlfFormer407, loader: DataLoader, cfg: TrainConfig, val_df: pd.DataFrame) -> Dict[str, float]:
    device = torch.device(cfg.device)
    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and cfg.device == "cuda") else torch.float32
    use_amp = cfg.use_bf16 and cfg.device == "cuda"
    model.eval()
    ys, ps, hums, ridxs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            mol_b = {k: v.to(device, non_blocking=True) for k, v in batch["mol"].items()}
            pock_b = {k: v.to(device, non_blocking=True) for k, v in batch["pocket"].items()}
            phys = batch["phys_vec"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                out = model(mol_b, batch["seqs"], pock_b, phys)
            ys.append(batch["y"].numpy())
            ps.append(torch.sigmoid(out["act_logit"]).float().cpu().numpy())
            hums.append(batch["is_human"].numpy())
            ridxs.append(batch["row_idx"].numpy())

    y = np.concatenate(ys)
    p = np.concatenate(ps)
    h = np.concatenate(hums)
    ridx = np.concatenate(ridxs)

    global_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.5
    global_ap = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else 0.0
    hm = h == 1
    human_auc = float(roc_auc_score(y[hm], p[hm])) if (hm.sum() > 10 and len(np.unique(y[hm])) == 2) else global_auc

    # Per-OR AUROC on human ORs with >=1 pos & >=5 neg
    tmp = pd.DataFrame({"orig_idx": ridx, "y": y, "p": p}).merge(val_df[["orig_idx", "atlas_gene"]], on="orig_idx", how="left")
    per_or = []
    for _, grp in tmp.dropna(subset=["atlas_gene"]).groupby("atlas_gene"):
        yv = grp["y"].values
        if yv.sum() >= 1 and (len(yv) - yv.sum()) >= 5:
            per_or.append(float(roc_auc_score(yv, grp["p"].values)))
    per_or_auc = float(np.mean(per_or)) if per_or else human_auc

    # EF@10% on human assays
    yh, ph = (y[hm], p[hm]) if hm.sum() >= 20 else (y, p)
    n10 = max(1, int(0.10 * len(yh)))
    ef10 = float(yh[np.argsort(-ph)[:n10]].mean() / max(yh.mean(), 1e-6))

    return {
        "global_auroc": round(global_auc, 4),
        "human_auroc": round(human_auc, 4),
        "per_or_auroc": round(per_or_auc, 4),
        "auprc": round(global_ap, 4),
        "ef10": round(ef10, 2),
        "oof_idx": ridx,
        "oof_prob": p,
    }


def run_stage2(cfg: TrainConfig, cache: Mol3DGraphCache, s1_ckpt: Path) -> List[Path]:
    t0 = time.time()
    print("\n" + "=" * 80, flush=True)
    print(
        f"[Stage 2] OlfFormer-407 Training: {cfg.s2_n_folds} Murcko Folds x {len(cfg.s2_seeds)} Seeds "
        f"= {cfg.s2_n_folds * len(cfg.s2_seeds)} Models (max {cfg.s2_max_hours:.1f}h)",
        flush=True,
    )
    print("=" * 80, flush=True)

    m2 = pd.read_parquet(cfg.data_dir / "m2or_clean_46k.parquet").reset_index(drop=True)
    # Merge non-overlapping Mainland 2015 Human OR Dose-Response curves (extra pEC50 + activation signal!)
    ml_p = cfg.data_dir / "mainland_2015_dr_extra.parquet"
    if ml_p.exists():
        ml_df = pd.read_parquet(ml_p)
        if len(ml_df):
            ml_df["species"] = "homo sapiens"
            ml_df["is_human"] = 1
            ml_df["sample_weight"] = 4.0  # High-quality full concentration-response curve!
            m2 = pd.concat([m2, ml_df[[c for c in ml_df.columns if c in m2.columns]]], ignore_index=True)
    m2["orig_idx"] = np.arange(len(m2))
    if cfg.mode == "smoke_test":
        # Balanced subsample of 800 M2OR human+mouse pairs for 1-minute smoke test
        pos_s = m2[m2["responsive"] == 1].head(180)
        neg_s = m2[m2["responsive"] == 0].head(620)
        m2 = pd.concat([pos_s, neg_s], ignore_index=True)
        m2["orig_idx"] = np.arange(len(m2))

    cache.ensure_smiles(m2["smiles"].unique().tolist(), num_workers=cfg.featurize_workers)
    pockets = TwoStatePocketStore(cfg.data_dir / "atlas_814_pockets_3d.npz")
    phys_lookup = build_physics_lookup(cfg)

    # Strict Murcko-scaffold K-fold split over unique molecules so zero scaffolds leak!
    uniq_smis = sorted(m2["smiles"].unique().tolist())
    smi_folds = make_scaffold_folds(uniq_smis, n_folds=cfg.s2_n_folds, seed=42)
    smi_to_fold = dict(zip(uniq_smis, smi_folds))
    m2["fold"] = m2["smiles"].map(smi_to_fold)

    s1_state = torch.load(s1_ckpt, map_location="cpu", weights_only=False)
    device = torch.device(cfg.device)
    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and cfg.device == "cuda") else torch.float32
    use_amp = cfg.use_bf16 and cfg.device == "cuda"

    ckpt_paths: List[Path] = []
    oof_preds = np.full(len(m2), np.nan, dtype=np.float32)
    oof_counts = np.zeros(len(m2), dtype=np.int32)
    fold_reports = []

    total_runs = cfg.s2_n_folds * len(cfg.s2_seeds)
    run_i = 0

    for fold in range(cfg.s2_n_folds):
        tr_df = m2[m2["fold"] != fold].reset_index(drop=True)
        va_df = m2[m2["fold"] == fold].reset_index(drop=True)
        tr_ds = M2ORPairDataset(tr_df, cache, pockets, phys_lookup)
        va_ds = M2ORPairDataset(va_df, cache, pockets, phys_lookup)

        # Class-balanced sampler (positive rate ~25% per batch for sharp gradient signal!)
        y_tr = np.array([r["y"] for r in tr_ds.rows], dtype=np.float32)
        n_pos = max(1.0, float(y_tr.sum()))
        n_neg = max(1.0, float(len(y_tr) - n_pos))
        sw_tr = np.where(y_tr > 0.5, 0.30 / n_pos, 0.70 / n_neg)
        # In production cap epoch steps cleanly at ~48k balanced draws per epoch
        n_draws = min(len(tr_ds), 48000)

        va_loader = DataLoader(va_ds, batch_size=cfg.s2_batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_m2or)

        for seed in cfg.s2_seeds:
            run_i += 1
            ckpt_p = cfg.out_dir / "checkpoints" / "stage2" / f"olfformer407_fold{fold}_seed{seed}.pt"
            meta_p = cfg.out_dir / "checkpoints" / "stage2" / f"olfformer407_fold{fold}_seed{seed}.json"

            if ckpt_p.exists() and meta_p.exists():
                print(f"  [Stage 2] Found completed fold={fold} seed={seed} -> resuming cleanly!", flush=True)
                ckpt_paths.append(ckpt_p)
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                fold_reports.append(meta)
                continue

            if (time.time() - t0) / 3600.0 >= cfg.s2_max_hours and len(ckpt_paths) >= 1:
                print(f"  [Stage 2] Wall-clock budget ({cfg.s2_max_hours:.1f}h) reached after {len(ckpt_paths)} models -> proceeding!", flush=True)
                break

            torch.manual_seed(seed + fold * 100)
            np.random.seed(seed + fold * 100)

            mol_enc = Mol3DOdorEncoder(d_model=cfg.mol_d_model, n_layers=cfg.mol_n_layers, n_heads=cfg.mol_n_heads, dropout=0.10)
            mol_enc.load_state_dict(s1_state["model"], strict=True)
            esm_enc = ESM2LoRAEncoder(
                model_name=cfg.esm_model_name,
                out_dim=cfg.mol_d_model,
                lora_layers=cfg.esm_lora_layers,
                lora_r=cfg.esm_lora_r,
                lora_alpha=cfg.esm_lora_alpha,
                use_surrogate=cfg.use_surrogate_esm,
                cache_dir=str(cfg.cache_dir / "hf"),
            )
            model = OlfFormer407(
                mol_encoder=mol_enc,
                esm_encoder=esm_enc,
                d_model=cfg.mol_d_model,
                pocket_layers=cfg.pocket_n_layers,
                cross_layers=cfg.cross_n_layers,
                n_heads=cfg.mol_n_heads,
                dropout=0.12,
                physics_drop_prob=cfg.s2_physics_drop_prob,
            ).to(device)

            # Differential learning rates: gentle LR for pretrained Mol3D & ESM-2 LoRA, faster LR for new cross-attention heads
            lora_params = esm_enc.lora_parameters()
            mol_params = list(mol_enc.parameters())
            lora_ids = {id(p) for p in lora_params}
            mol_ids = {id(p) for p in mol_params}
            head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in lora_ids and id(p) not in mol_ids]

            opt = torch.optim.AdamW([
                {"params": head_params, "lr": cfg.s2_lr_head, "weight_decay": 1e-2},
                {"params": lora_params, "lr": cfg.s2_lr_lora, "weight_decay": 1e-2},
                {"params": mol_params, "lr": cfg.s2_lr_lora * 0.75, "weight_decay": 1e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.s2_epochs), eta_min=5e-6)

            n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n  --- [Run {run_i}/{total_runs}] Fold {fold} Seed {seed} | Train={len(tr_ds):,} Val={len(va_ds):,} | Trainable={n_train_p/1e6:.2f}M ---", flush=True)

            best_h_auc = -1.0
            best_eval = None
            per_model_budget_h = max(0.15, (cfg.s2_max_hours - (time.time() - t0) / 3600.0) / max(1, total_runs - run_i + 1))
            run_t0 = time.time()

            for ep in range(1, cfg.s2_epochs + 1):
                ep_t0 = time.time()
                sampler = WeightedRandomSampler(weights=torch.from_numpy(sw_tr).double(), num_samples=n_draws, replacement=True)
                tr_loader = DataLoader(tr_ds, batch_size=cfg.s2_batch_size, sampler=sampler, num_workers=0, collate_fn=collate_m2or)

                model.train()
                opt.zero_grad(set_to_none=True)
                tr_loss, n_st = 0.0, 0
                for step_i, batch in enumerate(tr_loader, 1):
                    mol_b = {k: v.to(device, non_blocking=True) for k, v in batch["mol"].items()}
                    pock_b = {k: v.to(device, non_blocking=True) for k, v in batch["pocket"].items()}
                    phys = batch["phys_vec"].to(device, non_blocking=True)
                    y = batch["y"].to(device, non_blocking=True)
                    w = batch["weight"].to(device, non_blocking=True)
                    ec = batch["pec50"].to(device, non_blocking=True)
                    h_ec = batch["has_ec"].to(device, non_blocking=True)
                    dg = batch["dg_tgt"].to(device, non_blocking=True)
                    h_dg = batch["has_dg"].to(device, non_blocking=True)
                    pol = batch["pol_tgt"].to(device, non_blocking=True)
                    h_pol = batch["has_pol"].to(device, non_blocking=True)

                    with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                        out = model(mol_b, batch["seqs"], pock_b, phys)
                        l_act = focal_bce_loss(out["act_logit"], y, w, gamma=1.5)
                        l_rk = pairwise_ranking_loss(out["act_logit"], y, margin=1.0)
                        l_ec = (F.smooth_l1_loss(out["pec50"], ec, reduction="none") * h_ec).sum() / h_ec.sum().clamp(min=1.0)
                        l_dg = (F.smooth_l1_loss(out["dg_eff"], dg, reduction="none") * h_dg).sum() / h_dg.sum().clamp(min=1.0)
                        l_pol = (F.smooth_l1_loss(out["ddg_pol"], pol, reduction="none") * h_pol).sum() / h_pol.sum().clamp(min=1.0)
                        loss = (l_act + 0.35 * l_rk + 0.30 * l_ec + 0.20 * l_dg + 0.25 * l_pol) / cfg.s2_grad_accum

                    loss.backward()
                    if step_i % cfg.s2_grad_accum == 0 or step_i == len(tr_loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    tr_loss += float(loss.item() * cfg.s2_grad_accum)
                    n_st += 1
                sched.step()

                ev = evaluate_fold(model, va_loader, cfg, va_df)
                print(
                    f"    [F{fold} S{seed} Ep {ep:02d}/{cfg.s2_epochs}] loss={tr_loss/max(1,n_st):.4f} | "
                    f"HumanAUROC={ev['human_auroc']:.4f} | Global={ev['global_auroc']:.4f} | "
                    f"PerOR={ev['per_or_auroc']:.4f} | EF10={ev['ef10']:.2f}x | {time.time()-ep_t0:.1f}s",
                    flush=True,
                )
                if ev["human_auroc"] > best_h_auc:
                    best_h_auc = ev["human_auroc"]
                    best_eval = ev
                    # Save ONLY trainable weights (compact! ~120 MB instead of 2.6 GB per fold!)
                    trainable_sd = {k: v.cpu() for k, v in model.state_dict().items() if not (k.startswith("esm_encoder.esm.") and "lora_" not in k)}
                    tmp_p = ckpt_p.with_suffix(".tmp.pt")
                    torch.save({"trainable_state": trainable_sd, "fold": fold, "seed": seed, "metrics": {k: v for k, v in ev.items() if not isinstance(v, np.ndarray)}}, tmp_p)
                    os.replace(tmp_p, ckpt_p)

                if (time.time() - run_t0) / 3600.0 >= per_model_budget_h:
                    print(f"    [F{fold} S{seed}] Hit per-model budget ({per_model_budget_h:.2f}h) -> saving best!", flush=True)
                    break

            ckpt_paths.append(ckpt_p)
            if best_eval is not None:
                idxs = best_eval["oof_idx"]
                probs = best_eval["oof_prob"]
                for ii, pp in zip(idxs, probs):
                    if np.isnan(oof_preds[ii]):
                        oof_preds[ii] = pp
                    else:
                        oof_preds[ii] = (oof_preds[ii] * oof_counts[ii] + pp) / (oof_counts[ii] + 1)
                    oof_counts[ii] += 1
                m_clean = {"fold": fold, "seed": seed, **{k: v for k, v in best_eval.items() if not isinstance(v, np.ndarray)}}
                meta_p.write_text(json.dumps(m_clean, indent=2), encoding="utf-8")
                fold_reports.append(m_clean)

            # Free GPU VRAM cleanly between models!
            del model, esm_enc, mol_enc, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Save complete Out-Of-Fold M2OR summary
    ok = np.isfinite(oof_preds)
    oof_summary = {"n_models": len(ckpt_paths), "folds": fold_reports}
    if ok.sum() > 20 and len(np.unique(m2.loc[ok, "responsive"])) == 2:
        y_all = m2.loc[ok, "responsive"].values
        p_all = oof_preds[ok]
        h_all = m2.loc[ok, "is_human"].values == 1
        oof_summary["oof_global_auroc"] = round(float(roc_auc_score(y_all, p_all)), 4)
        oof_summary["oof_human_auroc"] = round(float(roc_auc_score(y_all[h_all], p_all[h_all])), 4) if h_all.sum() > 10 and len(np.unique(y_all[h_all])) == 2 else oof_summary["oof_global_auroc"]
        oof_summary["oof_auprc"] = round(float(average_precision_score(y_all, p_all)), 4)
        print(f"\n[Stage 2 COMPLETE] Ensemble OOF Human AUROC = {oof_summary['oof_human_auroc']:.4f} | Global AUROC = {oof_summary['oof_global_auroc']:.4f} | Models = {len(ckpt_paths)}", flush=True)
    elif fold_reports:
        oof_summary["oof_human_auroc"] = round(float(np.mean([f["human_auroc"] for f in fold_reports if "human_auroc" in f])), 4)
        oof_summary["oof_global_auroc"] = round(float(np.mean([f["global_auroc"] for f in fold_reports if "global_auroc" in f])), 4)
        oof_summary["oof_per_or_auroc"] = round(float(np.mean([f["per_or_auroc"] for f in fold_reports if "per_or_auroc" in f])), 4)
        oof_summary["oof_auprc"] = round(float(np.mean([f["auprc"] for f in fold_reports if "auprc" in f])), 4)
        print(f"\n[Stage 2 RESUMED] Mean Fold Human AUROC = {oof_summary['oof_human_auroc']:.4f} | Global AUROC = {oof_summary['oof_global_auroc']:.4f} | Models = {len(ckpt_paths)}", flush=True)

    (cfg.out_dir / "checkpoints" / "stage2" / "STAGE2_SUMMARY.json").write_text(json.dumps(oof_summary, indent=2), encoding="utf-8")
    return ckpt_paths
