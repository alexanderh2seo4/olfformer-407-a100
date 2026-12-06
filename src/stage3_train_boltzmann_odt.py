"""Stage 3 (~12h on A100):
  Part A — Ultra-Fast Precomputed-Receptor Ensemble Inference across ALL 407 Human ORs x
           (All 645 Clean Atlas Odorants + All 1,751 Quantitative Threshold Molecules)
           using the 10-model Stage-2 OlfFormer-407 ensemble (mean + epistemic std!).
  Part B — 5-Fold Strict Murcko-Scaffold x 3-Seed = 15-Model Differentiable 407-OR
           Statistical-Mechanical Boltzmann Partition Thermostat (Boltzmann407ODTModel)
           jointly predicting Human Air ODT, Water ODT, Henry's Law Kaw, and Max pEC50!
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
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import TrainConfig
from data_utils import (
    Mol3DGraphCache,
    TwoStatePocketStore,
    collate_mol_graphs,
    collate_pockets,
    make_scaffold_folds,
)
from models import (
    Boltzmann407ODTModel,
    ESM2LoRAEncoder,
    Mol3DOdorEncoder,
    OlfFormer407,
    PHYSICS_PRIOR_DIM,
)
from stage2_train_olfformer407 import build_physics_lookup


@torch.no_grad()
def infer_407or_repertoire_ensemble(
    cfg: TrainConfig,
    cache: Mol3DGraphCache,
    s1_ckpt: Path,
    s2_ckpts: List[Path],
    target_smiles: List[str],
    smi_to_ik14: Dict[str, str],
) -> Path:
    """Compute 10-model ensemble mean + epistemic std over ALL 407 human ORs x all target molecules.
    Uses precomputed 407-OR ESM-2 embeddings per checkpoint for blazing A100 throughput!
    """
    out_npz = cfg.out_dir / "v4_repertoire_407or_ensemble.npz"
    if out_npz.exists():
        print(f"  [Stage 3A] Found cached 407-OR ensemble predictions -> {out_npz.name}", flush=True)
        return out_npz

    t0 = time.time()
    rec_df = pd.read_parquet(cfg.data_dir / "atlas_407or_receptors.parquet").sort_values("gene").reset_index(drop=True)
    genes = rec_df["gene"].tolist()
    seqs_407 = rec_df["sequence"].tolist()
    n_or = len(genes)

    valid_smis = [s for s in target_smiles if cache.get(s) is not None]
    n_mol = len(valid_smis)
    print(f"\n  [Stage 3A] Ensemble inference: {len(s2_ckpts)} models x {n_mol:,} molecules x {n_or} human ORs = {len(s2_ckpts)*n_mol*n_or:,} evaluations...", flush=True)

    pockets = TwoStatePocketStore(cfg.data_dir / "atlas_814_pockets_3d.npz")
    phys_lookup = build_physics_lookup(cfg)
    zero_phys = np.zeros(PHYSICS_PRIOR_DIM, dtype=np.float32)

    device = torch.device(cfg.device)
    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and cfg.device == "cuda") else torch.float32
    use_amp = cfg.use_bf16 and cfg.device == "cuda"

    # 1. Extract Stage-1 Mol3D embeddings, 138 percept probabilities, and Kaw prior for every molecule
    s1_state = torch.load(s1_ckpt, map_location="cpu", weights_only=False)
    mol_enc_s1 = Mol3DOdorEncoder(d_model=cfg.mol_d_model, n_layers=cfg.mol_n_layers, n_heads=cfg.mol_n_heads, dropout=0.0).to(device)
    mol_enc_s1.load_state_dict(s1_state["model"], strict=True)
    mol_enc_s1.eval()

    z_mol_all = np.zeros((n_mol, cfg.mol_d_model), dtype=np.float32)
    g_vec_all = np.zeros((n_mol, 24), dtype=np.float32)
    percepts_all = np.zeros((n_mol, 138), dtype=np.float32)
    kaw_prior_all = np.zeros((n_mol, 1), dtype=np.float32)

    bs_m = 128
    for i0 in range(0, n_mol, bs_m):
        sub_s = valid_smis[i0:i0 + bs_m]
        mb = collate_mol_graphs([cache.get(s) for s in sub_s])
        g_vec_all[i0:i0 + len(sub_s)] = mb["g_vec"].numpy()
        mb = {k: v.to(device) for k, v in mb.items()}
        with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
            o = mol_enc_s1.forward_pretrain(mb["atom_f"], mb["dist"], mb["bond"], mb["mask"], mb["g_vec"], dist_noise_std=0.0)
        z_mol_all[i0:i0 + len(sub_s)] = o["z_mol"].float().cpu().numpy()
        percepts_all[i0:i0 + len(sub_s)] = torch.sigmoid(o["percept_logits"]).float().cpu().numpy()
        kaw_prior_all[i0:i0 + len(sub_s), 0] = o["kaw_pred"].float().cpu().numpy()
    del mol_enc_s1

    # Pre-collate all 407 receptor pockets once!
    pock_407 = collate_pockets([pockets.get_pocket_tensors(g) for g in genes])
    pock_407 = {k: v.to(device) for k, v in pock_407.items()}

    # Running Welford mean & M2 variance across the Stage-2 ensemble models
    act_mean = np.zeros((n_mol, n_or), dtype=np.float32)
    act_m2 = np.zeros((n_mol, n_or), dtype=np.float32)
    dg_mean = np.zeros((n_mol, n_or), dtype=np.float32)
    ddg_mean = np.zeros((n_mol, n_or), dtype=np.float32)
    pec50_mean = np.zeros((n_mol, n_or), dtype=np.float32)

    # Instantiate base ESM-2 ONCE and swap LoRA/head trainable weights per ensemble checkpoint!
    esm_enc = ESM2LoRAEncoder(
        model_name=cfg.esm_model_name,
        out_dim=cfg.mol_d_model,
        lora_layers=cfg.esm_lora_layers,
        lora_r=cfg.esm_lora_r,
        lora_alpha=cfg.esm_lora_alpha,
        use_surrogate=cfg.use_surrogate_esm,
        cache_dir=str(cfg.cache_dir / "hf"),
    )
    mol_enc = Mol3DOdorEncoder(d_model=cfg.mol_d_model, n_layers=cfg.mol_n_layers, n_heads=cfg.mol_n_heads, dropout=0.0)
    model = OlfFormer407(
        mol_encoder=mol_enc,
        esm_encoder=esm_enc,
        d_model=cfg.mol_d_model,
        pocket_layers=cfg.pocket_n_layers,
        cross_layers=cfg.cross_n_layers,
        n_heads=cfg.mol_n_heads,
        dropout=0.0,
        physics_drop_prob=0.0,
    ).to(device)

    for m_idx, ckpt_p in enumerate(s2_ckpts, 1):
        mt0 = time.time()
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)["trainable_state"]
        model.load_state_dict(sd, strict=False)
        model.eval()

        # Precompute ALL 407 human OR ESM-2 embeddings ONCE for this model (~2s on A100!)
        z_esm_chunks = []
        for g0 in range(0, n_or, 32):
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                z_esm_chunks.append(model.esm_encoder(seqs_407[g0:g0 + 32], device))
        z_esm_407 = torch.cat(z_esm_chunks, dim=0)  # (407, D)

        # Precompute ALL 407 3D pocket encodings ONCE for this model!
        with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
            h_pock_407, z_pock_407, p_mask_407 = model.pocket_encoder(
                pock_407["act_aa"], pock_407["act_bw"], pock_407["act_sc"],
                pock_407["act_disp"], pock_407["act_mask"], pock_407["has_3d"],
            )
            h_pock_407 = h_pock_407 + z_esm_407.unsqueeze(1) * 0.35

        # Score every molecule against all 407 ORs in batched receptor chunks!
        or_chunk = min(n_or, cfg.s4_batch_size)
        for mi, smi in enumerate(valid_smis):
            mb = collate_mol_graphs([cache.get(smi)])
            mb = {k: v.to(device) for k, v in mb.items()}
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                h_atom_1, z_mol_1 = model.mol_encoder.encode(
                    mb["atom_f"], mb["dist"], mb["bond"], mb["mask"], mb["g_vec"]
                )
            ik14 = smi_to_ik14.get(smi, "")
            # Gather physics vectors for all 407 ORs for this molecule
            pv_407 = np.stack([phys_lookup.get((g, ik14), zero_phys) for g in genes])
            pv_t = torch.from_numpy(pv_407).to(device)

            act_row = np.zeros(n_or, dtype=np.float32)
            dg_row = np.zeros(n_or, dtype=np.float32)
            ddg_row = np.zeros(n_or, dtype=np.float32)
            ec_row = np.zeros(n_or, dtype=np.float32)

            for g0 in range(0, n_or, or_chunk):
                g1 = min(n_or, g0 + or_chunk)
                B = g1 - g0
                ha = h_atom_1.expand(B, -1, -1)
                am = mb["mask"].expand(B, -1)
                zm = z_mol_1.expand(B, -1)
                ze = z_esm_407[g0:g1]
                hp = h_pock_407[g0:g1]
                zp = z_pock_407[g0:g1]
                pm = p_mask_407[g0:g1]
                pv = pv_t[g0:g1]

                with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp):
                    ha_c, hp_c = ha, hp
                    for cblk in model.cross_blocks:
                        ha_c, hp_c, _ = cblk(ha_c, am, hp_c, pm)
                    am_f = am.unsqueeze(-1).to(ha_c.dtype)
                    pm_f = pm.unsqueeze(-1).to(hp_c.dtype)
                    z_cross = 0.5 * (
                        (ha_c * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)
                        + (hp_c * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)
                    )
                    has_p = pv[:, :1]
                    z_phys = model.phys_mlp(pv) * has_p
                    z_base = model.trunk(torch.cat([zm, ze, zp, z_cross, zm * ze], dim=-1))
                    gate = model.phys_gate(torch.cat([z_base, z_phys, has_p], dim=-1))
                    zf = z_base + gate * z_phys

                    act_row[g0:g1] = torch.sigmoid(model.head_act(zf).squeeze(-1)).float().cpu().numpy()
                    dg_row[g0:g1] = model.head_dg_eff(zf).squeeze(-1).float().cpu().numpy()
                    ddg_row[g0:g1] = model.head_ddg_pol(zf).squeeze(-1).float().cpu().numpy()
                    ec_row[g0:g1] = model.head_pec50(zf).squeeze(-1).float().cpu().numpy()

            # Welford online ensemble update
            delta = act_row - act_mean[mi]
            act_mean[mi] += delta / m_idx
            act_m2[mi] += delta * (act_row - act_mean[mi])
            dg_mean[mi] += (dg_row - dg_mean[mi]) / m_idx
            ddg_mean[mi] += (ddg_row - ddg_mean[mi]) / m_idx
            pec50_mean[mi] += (ec_row - pec50_mean[mi]) / m_idx

        print(f"    [Stage 3A] Model {m_idx}/{len(s2_ckpts)} done in {time.time()-mt0:.1f}s", flush=True)

    act_std = np.sqrt(act_m2 / max(1, len(s2_ckpts) - 1)).astype(np.float16) if len(s2_ckpts) > 1 else np.zeros_like(act_mean, dtype=np.float16)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        genes=np.array(genes),
        smiles=np.array(valid_smis),
        act_mean=act_mean.astype(np.float16),
        act_std=act_std,
        dg_mean=dg_mean.astype(np.float16),
        ddg_mean=ddg_mean.astype(np.float16),
        pec50_mean=pec50_mean.astype(np.float16),
        z_mol=z_mol_all.astype(np.float16),
        g_vec=g_vec_all.astype(np.float32),
        percepts=percepts_all.astype(np.float16),
        kaw_prior=kaw_prior_all.astype(np.float32),
    )
    os.replace(tmp_npz, out_npz)
    print(f"  [Stage 3A] Saved 407-OR ensemble tensor ({n_mol:,} x {n_or}) in {(time.time()-t0)/60:.2f} min -> {out_npz.name}", flush=True)
    return out_npz


def run_stage3(cfg: TrainConfig, cache: Mol3DGraphCache, s1_ckpt: Path, s2_ckpts: List[Path]) -> Tuple[Path, List[Path], Dict]:
    t0 = time.time()
    print("\n" + "=" * 80, flush=True)
    print(
        f"[Stage 3] Differentiable 407-OR Boltzmann Partition Thermostat & Human ODT Foundation "
        f"({cfg.s3_n_folds} Folds x {len(cfg.s3_seeds)} Seeds = {cfg.s3_n_folds * len(cfg.s3_seeds)} Models)",
        flush=True,
    )
    print("=" * 80, flush=True)

    qt = pd.read_parquet(cfg.data_dir / "thresholds_master_1861.parquet").reset_index(drop=True)
    at = pd.read_parquet(cfg.data_dir / "atlas_645_odorants_v3.parquet").reset_index(drop=True)

    if cfg.mode == "smoke_test":
        qt = qt.head(250).reset_index(drop=True)
    # Combine all unique SMILES from both Quantitative Thresholds (1,751) and Atlas (645)
    smi_to_ik14: Dict[str, str] = {}
    for s, ik in zip(qt["SMILES"], qt["ik14"]):
        if isinstance(s, str) and s:
            smi_to_ik14[s] = str(ik)[:14]
    for s, ik in zip(at["smiles"], at["inchikey"]):
        if isinstance(s, str) and s:
            smi_to_ik14[s] = str(ik)[:14]
    target_smiles = sorted(smi_to_ik14.keys())
    cache.ensure_smiles(target_smiles, num_workers=cfg.featurize_workers)

    # Part A: Full 407-OR Ensemble Inference
    rep_npz = infer_407or_repertoire_ensemble(cfg, cache, s1_ckpt, s2_ckpts, target_smiles, smi_to_ik14)
    z = np.load(rep_npz, allow_pickle=True)
    smi_list = [str(s) for s in z["smiles"]]
    smi_to_row = {s: i for i, s in enumerate(smi_list)}

    act_all = z["act_mean"].astype(np.float32)
    dg_all = z["dg_mean"].astype(np.float32)
    ddg_all = z["ddg_mean"].astype(np.float32)
    z_mol_all = z["z_mol"].astype(np.float32)
    g_vec_all = z["g_vec"].astype(np.float32)
    perc_all = z["percepts"].astype(np.float32)
    kaw_p_all = z["kaw_prior"].astype(np.float32)

    # Build ODT supervised dataset (only molecules present in rep_npz)
    qt["rep_idx"] = qt["SMILES"].map(smi_to_row)
    qt_v = qt.dropna(subset=["rep_idx"]).copy().reset_index(drop=True)
    qt_v["rep_idx"] = qt_v["rep_idx"].astype(int)
    n_q = len(qt_v)
    ridx = qt_v["rep_idx"].values

    y_air = pd.to_numeric(qt_v["Air_ODT_log10_ng_per_L"], errors="coerce").values.astype(np.float32)
    y_wat = pd.to_numeric(qt_v["Water_ODT_log10_mol_L"], errors="coerce").values.astype(np.float32)
    y_kaw = pd.to_numeric(qt_v["Exp_Log10_Kaw"], errors="coerce").values.astype(np.float32)
    y_pec = pd.to_numeric(qt_v["Human_OR_Max_pEC50"], errors="coerce").values.astype(np.float32)

    m_air = np.isfinite(y_air).astype(np.float32)
    m_wat = np.isfinite(y_wat).astype(np.float32)
    m_kaw = np.isfinite(y_kaw).astype(np.float32)
    m_pec = np.isfinite(y_pec).astype(np.float32)
    y_air_z = np.nan_to_num(y_air, nan=0.0)
    y_wat_z = np.nan_to_num(y_wat, nan=0.0)
    y_kaw_z = np.nan_to_num(y_kaw, nan=0.0)
    y_pec_z = np.nan_to_num(y_pec, nan=0.0)

    # Strict Murcko-scaffold K-fold split!
    folds = make_scaffold_folds(qt_v["SMILES"].tolist(), n_folds=cfg.s3_n_folds, seed=42)
    device = torch.device(cfg.device)

    oof_air = np.zeros(n_q, dtype=np.float32)
    oof_wat = np.zeros(n_q, dtype=np.float32)
    oof_kaw = np.zeros(n_q, dtype=np.float32)
    oof_dgb = np.zeros(n_q, dtype=np.float32)
    oof_cnt = np.zeros(n_q, dtype=np.int32)
    s3_ckpts: List[Path] = []

    def make_tensors(sel: np.ndarray) -> TensorDataset:
        ri = ridx[sel]
        return TensorDataset(
            torch.from_numpy(act_all[ri]),
            torch.from_numpy(dg_all[ri]),
            torch.from_numpy(ddg_all[ri]),
            torch.from_numpy(z_mol_all[ri]),
            torch.from_numpy(g_vec_all[ri]),
            torch.from_numpy(perc_all[ri]),
            torch.from_numpy(kaw_p_all[ri]),
            torch.from_numpy(y_air_z[sel]),
            torch.from_numpy(m_air[sel]),
            torch.from_numpy(y_wat_z[sel]),
            torch.from_numpy(m_wat[sel]),
            torch.from_numpy(y_kaw_z[sel]),
            torch.from_numpy(m_kaw[sel]),
            torch.from_numpy(y_pec_z[sel]),
            torch.from_numpy(m_pec[sel]),
        )

    for fold in range(cfg.s3_n_folds):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        tr_loader = DataLoader(make_tensors(tr_idx), batch_size=cfg.s3_batch_size, shuffle=True)
        va_ds = make_tensors(va_idx)

        for seed in cfg.s3_seeds:
            ckpt_p = cfg.out_dir / "checkpoints" / "stage3" / f"boltzmann407_odt_fold{fold}_seed{seed}.pt"
            torch.manual_seed(seed + fold * 31)
            np.random.seed(seed + fold * 31)

            model = Boltzmann407ODTModel(
                n_ors=act_all.shape[1], mol_dim=z_mol_all.shape[1], n_percepts=perc_all.shape[1], hidden=256, dropout=0.20
            ).to(device)

            if ckpt_p.exists():
                model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False)["model"])
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=cfg.s3_lr, weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.s3_epochs), eta_min=1e-5)
                best_val = 1e9
                best_sd = None

                # Pre-move small validation tensors to device
                va_t = [t.to(device) for t in va_ds.tensors]
                for ep in range(1, cfg.s3_epochs + 1):
                    model.train()
                    for bt in tr_loader:
                        bt = [t.to(device) for t in bt]
                        a_p, dg_p, ddg_p, zm, gv, pp, kp, ya, ma, yw, mw, yk, mk, yp, mp = bt
                        opt.zero_grad(set_to_none=True)
                        o = model(a_p, dg_p, ddg_p, zm, gv, pp, kp)
                        l_air = (F.smooth_l1_loss(o["air_odt_pred"], ya, reduction="none") * ma).sum() / ma.sum().clamp(min=1.0)
                        l_wat = (F.smooth_l1_loss(o["water_odt_pred"], yw, reduction="none") * mw).sum() / mw.sum().clamp(min=1.0)
                        l_kaw = (F.smooth_l1_loss(o["kaw_pred"], yk, reduction="none") * mk).sum() / mk.sum().clamp(min=1.0)
                        l_pec = (F.smooth_l1_loss(o["max_pec50_pred"], yp, reduction="none") * mp).sum() / mp.sum().clamp(min=1.0)
                        # Mild L2 regularization on per-receptor gain & metal shifts so physical priors stay smooth
                        l_reg = 1e-3 * (model.log_rec_gain.pow(2).mean() + model.rec_metal_shift.pow(2).mean())
                        loss = 2.0 * l_air + 1.5 * l_wat + 0.8 * l_kaw + 0.5 * l_pec + l_reg
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.no_grad():
                        vo = model(*va_t[:7])
                        v_air = (torch.abs(vo["air_odt_pred"] - va_t[7]) * va_t[8]).sum() / va_t[8].sum().clamp(min=1.0)
                        v_wat = (torch.abs(vo["water_odt_pred"] - va_t[9]) * va_t[10]).sum() / va_t[10].sum().clamp(min=1.0)
                        v_score = float(1.2 * v_air.item() + 1.0 * v_wat.item())
                        if v_score < best_val:
                            best_val = v_score
                            best_sd = {k: v.cpu() for k, v in model.state_dict().items()}

                tmp_p = ckpt_p.with_suffix(".tmp.pt")
                torch.save({"model": best_sd, "fold": fold, "seed": seed, "best_val_mae": best_val}, tmp_p)
                os.replace(tmp_p, ckpt_p)
                model.load_state_dict(best_sd)

            s3_ckpts.append(ckpt_p)
            model.eval()
            with torch.no_grad():
                va_t = [t.to(device) for t in va_ds.tensors[:7]]
                vo = model(*va_t)
                pa = vo["air_odt_pred"].cpu().numpy()
                pw = vo["water_odt_pred"].cpu().numpy()
                pk = vo["kaw_pred"].cpu().numpy()
                pdg = vo["dg_boltz_kcal"].cpu().numpy()
                for local_i, gi in enumerate(va_idx):
                    oof_air[gi] += pa[local_i]
                    oof_wat[gi] += pw[local_i]
                    oof_kaw[gi] += pk[local_i]
                    oof_dgb[gi] += pdg[local_i]
                    oof_cnt[gi] += 1

    oof_air /= np.maximum(oof_cnt, 1)
    oof_wat /= np.maximum(oof_cnt, 1)
    oof_kaw /= np.maximum(oof_cnt, 1)
    oof_dgb /= np.maximum(oof_cnt, 1)

    def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        ok = (mask > 0.5) & np.isfinite(y_true) & np.isfinite(y_pred)
        yt, yp = y_true[ok], y_pred[ok]
        if len(yt) < 5:
            return {"n": int(len(yt))}
        r, _ = stats.pearsonr(yt, yp) if np.std(yp) > 1e-6 else (0.0, 1.0)
        rho, _ = stats.spearmanr(yt, yp)
        r2 = 1.0 - float(np.sum((yt - yp) ** 2) / max(np.sum((yt - yt.mean()) ** 2), 1e-9))
        return {
            "n": int(len(yt)),
            "pearson_r": round(float(r), 4),
            "spearman_rho": round(float(rho), 4),
            "r2": round(float(r2), 4),
            "mae_log10": round(float(np.mean(np.abs(yt - yp))), 3),
            "rmse_log10": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 3),
        }

    odt_summary = {
        "n_models": len(s3_ckpts),
        "strict_scaffold_oof_air_odt": reg_metrics(y_air, oof_air, m_air),
        "strict_scaffold_oof_water_odt": reg_metrics(y_wat, oof_wat, m_wat),
        "strict_scaffold_oof_kaw": reg_metrics(y_kaw, oof_kaw, m_kaw),
        "formulair_oof_water_odt": reg_metrics(y_wat, oof_wat, m_wat * qt_v["in_formulair"].values.astype(np.float32)),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }

    qt_v["v4_oof_air_odt_log10_ngL"] = oof_air
    qt_v["v4_oof_water_odt_log10_molL"] = oof_wat
    qt_v["v4_oof_kaw"] = oof_kaw
    qt_v["v4_oof_dg_boltz_407or_kcal"] = oof_dgb
    qt_v.to_csv(cfg.out_dir / "v4_odt_scaffold_oof_predictions.csv", index=False)
    (cfg.out_dir / "checkpoints" / "stage3" / "STAGE3_ODT_SUMMARY.json").write_text(json.dumps(odt_summary, indent=2), encoding="utf-8")

    print("\n[Stage 3 COMPLETE] Strict Murcko-Scaffold OOF Human ODT Verification:", flush=True)
    print("  Air ODT  :", json.dumps(odt_summary["strict_scaffold_oof_air_odt"]), flush=True)
    print("  Water ODT:", json.dumps(odt_summary["strict_scaffold_oof_water_odt"]), flush=True)
    print("  Henry Kaw:", json.dumps(odt_summary["strict_scaffold_oof_kaw"]), flush=True)
    return rep_npz, s3_ckpts, odt_summary
