"""Stage 4+5 (~4-6h on A100):
  1. Full 10x15 Ensemble Prediction across ALL 407 Human ORs x 645 Clean Smellable Odorants
     (138/138 Formulair) + Epistemic Uncertainty + Predicted Air/Water ODT + 138 Odor Notes.
  2. Complete V4 vs. V3 Scientific Audit (24 Landmark Published Human OR Benchmarks + M2OR
     Cold-Scaffold AUROC + Multi-Receptor Boltzmann ODT Parity Figure).
  3. Generates 100% Drop-In CalNew Web Atlas Replacement Files (`v4_dropin/` &
     `calnew_v4_a100_atlas_dropin.tar.gz`) that plug straight into http://127.0.0.1:8407!
"""
from __future__ import annotations

import json
import math
import tarfile
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch

from config import TrainConfig
from models import Boltzmann407ODTModel

GROUPS_16 = [
    ("01 Carboxylic Acids",    "01_Carboxylic_Acids"),
    ("02 Aliph. Aldehydes",    "02_Aliphatic_Aldehydes"),
    ("03 Muguet/Arom. Ald.",   "03_Aromatic_Muguet_Aldehydes"),
    ("04 Marine/Calone",       "04_Marine_Benzodioxepinones"),
    ("05 Ambergris/Bulky",     "05_Ambergris_Bulky_Terpenoids"),
    ("06 Musks (Macro/Poly)",  "06_Musks_Macro_Poly_Linear"),
    ("07 Sandalwood",          "07_Sandalwood_Campholenic"),
    ("08 Woody/Sesquiterp.",   "08_Woody_Vetiver_Patchouli_Sesquiterpenes"),
    ("09 Floral/Ionone/Rose",  "09_Floral_Rose_Violet_Ionone_Jasmine"),
    ("10 Sulfur/Thiols",       "10_Sulfur_Thiols_Thioesters"),
    ("11 Pyrazines/Earthy",    "11_Pyrazines_Earthy_Geosmin_Musty"),
    ("12 Lactones/Esters",     "12_Lactones_Caramel_Gourmand_Esters"),
    ("13 Mint/Herbal/Camph.",  "13_Mint_Cooling_Herbal_Camphor"),
    ("14 Green/Ketones/Alc.",  "14_Green_Galbanum_Cassis_Alcohols_Ketones"),
    ("15 Animalic/Ster./Amine","15_Animalic_Steroids_Phenols_Smoke_Indoles_Amines"),
    ("16 Blockers/Nitr./Halo", "16_Nitriles_Salicylates_Antagonist_Probes"),
]


@torch.no_grad()
def predict_odt_ensemble_all_mols(cfg: TrainConfig, rep_npz: Path, s3_ckpts: List[Path]) -> Dict[str, np.ndarray]:
    z = np.load(rep_npz, allow_pickle=True)
    act = torch.from_numpy(z["act_mean"].astype(np.float32))
    dg = torch.from_numpy(z["dg_mean"].astype(np.float32))
    ddg = torch.from_numpy(z["ddg_mean"].astype(np.float32))
    zm = torch.from_numpy(z["z_mol"].astype(np.float32))
    gv = torch.from_numpy(z["g_vec"].astype(np.float32))
    pp = torch.from_numpy(z["percepts"].astype(np.float32))
    kp = torch.from_numpy(z["kaw_prior"].astype(np.float32))

    device = torch.device(cfg.device)
    n_m = len(act)
    air_ens = np.zeros((len(s3_ckpts), n_m), dtype=np.float32)
    wat_ens = np.zeros((len(s3_ckpts), n_m), dtype=np.float32)
    kaw_ens = np.zeros((len(s3_ckpts), n_m), dtype=np.float32)
    dgb_ens = np.zeros((len(s3_ckpts), n_m), dtype=np.float32)

    model = Boltzmann407ODTModel(n_ors=act.shape[1], mol_dim=zm.shape[1], n_percepts=pp.shape[1], hidden=256, dropout=0.0).to(device)
    for k, cp in enumerate(s3_ckpts):
        model.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model"])
        model.eval()
        for i0 in range(0, n_m, 256):
            i1 = min(n_m, i0 + 256)
            o = model(
                act[i0:i1].to(device), dg[i0:i1].to(device), ddg[i0:i1].to(device),
                zm[i0:i1].to(device), gv[i0:i1].to(device), pp[i0:i1].to(device), kp[i0:i1].to(device),
            )
            air_ens[k, i0:i1] = o["air_odt_pred"].cpu().numpy()
            wat_ens[k, i0:i1] = o["water_odt_pred"].cpu().numpy()
            kaw_ens[k, i0:i1] = o["kaw_pred"].cpu().numpy()
            dgb_ens[k, i0:i1] = o["dg_boltz_kcal"].cpu().numpy()

    return {
        "smiles": [str(s) for s in z["smiles"]],
        "air_mean": air_ens.mean(axis=0),
        "air_std": air_ens.std(axis=0),
        "wat_mean": wat_ens.mean(axis=0),
        "wat_std": wat_ens.std(axis=0),
        "kaw_mean": kaw_ens.mean(axis=0),
        "dgb_mean": dgb_ens.mean(axis=0),
    }


def plot_v4_audit_figures(cfg: TrainConfig, odt_df: pd.DataFrame, odt_summary: Dict, s2_summary: Dict) -> None:
    """Publication White & Black Matplotlib Figure comparing V4 A100 OOF predictions vs. Experimental ODT."""
    INK = "#111827"
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), facecolor="#ffffff", constrained_layout=True)
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(INK)
        ax.spines["bottom"].set_color(INK)
        ax.grid(True, ls=":", color="#e5e7eb", lw=0.6)

    # Panel A: Strict Scaffold OOF Human Air ODT Parity
    ax = axes[0]
    a_df = odt_df.dropna(subset=["Air_ODT_log10_ng_per_L", "v4_oof_air_odt_log10_ngL"])
    if len(a_df):
        is_f = a_df["in_formulair"].astype(bool).values
        ax.scatter(a_df.loc[~is_f, "Air_ODT_log10_ng_per_L"], a_df.loc[~is_f, "v4_oof_air_odt_log10_ngL"], s=16, c="#9ca3af", alpha=0.65, edgecolors="none", label="General Odorants")
        ax.scatter(a_df.loc[is_f, "Air_ODT_log10_ng_per_L"], a_df.loc[is_f, "v4_oof_air_odt_log10_ngL"], s=32, c="#059669", edgecolors=INK, lw=0.45, label=f"Formulair ({int(is_f.sum())})")
        lo = min(a_df["Air_ODT_log10_ng_per_L"].min(), a_df["v4_oof_air_odt_log10_ngL"].min()) - 0.5
        hi = max(a_df["Air_ODT_log10_ng_per_L"].max(), a_df["v4_oof_air_odt_log10_ngL"].max()) + 0.5
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1.1, ls="--", label="1:1 Parity")
        ax.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color="#e5e7eb", alpha=0.45)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    sa = odt_summary.get("strict_scaffold_oof_air_odt", {})
    ax.set_xlabel(r"Measured Human Air ODT $\log_{10}(\mathrm{ng/L})$", fontsize=9, fontweight="bold", color=INK)
    ax.set_ylabel(r"OlfFormer-407 Boltzmann Air ODT (OOF)", fontsize=9, fontweight="bold", color=INK)
    ax.set_title(f"A. V4 Human Air ODT (Scaffold OOF, n={sa.get('n', 0)})\nr={sa.get('pearson_r', 0):.3f}, ρ={sa.get('spearman_rho', 0):.3f}, R²={sa.get('r2', 0):.3f}, MAE={sa.get('mae_log10', 0):.2f}", fontsize=9.5, fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor=INK, fontsize=7.5, loc="upper left")

    # Panel B: Strict Scaffold OOF Human Water ODT Parity (n~1300!)
    ax = axes[1]
    w_df = odt_df.dropna(subset=["Water_ODT_log10_mol_L", "v4_oof_water_odt_log10_molL"])
    if len(w_df):
        is_f = w_df["in_formulair"].astype(bool).values
        ax.scatter(w_df.loc[~is_f, "Water_ODT_log10_mol_L"], w_df.loc[~is_f, "v4_oof_water_odt_log10_molL"], s=14, c="#9ca3af", alpha=0.55, edgecolors="none", label="General Odorants")
        ax.scatter(w_df.loc[is_f, "Water_ODT_log10_mol_L"], w_df.loc[is_f, "v4_oof_water_odt_log10_molL"], s=28, c="#0284c7", edgecolors=INK, lw=0.45, label=f"Formulair ({int(is_f.sum())})")
        lo = min(w_df["Water_ODT_log10_mol_L"].min(), w_df["v4_oof_water_odt_log10_molL"].min()) - 0.5
        hi = max(w_df["Water_ODT_log10_mol_L"].max(), w_df["v4_oof_water_odt_log10_molL"].max()) + 0.5
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1.1, ls="--", label="1:1 Parity")
        ax.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color="#e5e7eb", alpha=0.45)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    sw = odt_summary.get("strict_scaffold_oof_water_odt", {})
    ax.set_xlabel(r"Measured Human Water ODT $\log_{10}(\mathrm{mol/L})$", fontsize=9, fontweight="bold", color=INK)
    ax.set_ylabel(r"OlfFormer-407 Boltzmann Water ODT (OOF)", fontsize=9, fontweight="bold", color=INK)
    ax.set_title(f"B. V4 Human Water ODT (Scaffold OOF, n={sw.get('n', 0)})\nr={sw.get('pearson_r', 0):.3f}, ρ={sw.get('spearman_rho', 0):.3f}, R²={sw.get('r2', 0):.3f}, MAE={sw.get('mae_log10', 0):.2f}", fontsize=9.5, fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor=INK, fontsize=7.5, loc="upper left")

    # Panel C: V3 Docking Baseline vs. V4 A100 OlfFormer-407 Improvement Bar Chart
    ax = axes[2]
    v3_base = json.loads((cfg.data_dir / "v3_baseline_metrics.json").read_text(encoding="utf-8"))
    v3_m2 = v3_base["m2or_and_literature"]["m2or_metrics"]["ago_selectivity_score"]["global_auroc"]
    v3_air = v3_base["odt_threshold_correlation"]["cv_5fold_multireceptor_c90"]["pearson_r"]
    v3_wat = v3_base["odt_threshold_correlation"]["water_and_pec50_correlations"]["cv_5fold_multireceptor_Water_ODT"]["pearson_r"]

    v4_m2 = s2_summary.get("oof_human_auroc", s2_summary.get("oof_global_auroc", 0.5))
    v4_air = sa.get("pearson_r", 0.0)
    v4_wat = sw.get("pearson_r", 0.0)

    labels = ["M2OR Human\nAUROC", "Air ODT\nPearson r", "Water ODT\nPearson r"]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, [v3_m2, v3_air, v3_wat], width=0.34, color="#d1d5db", edgecolor=INK, lw=0.8, label="V3 Physics Docking")
    ax.bar(x + 0.18, [v4_m2, v4_air, v4_wat], width=0.34, color="#059669", edgecolor=INK, lw=0.8, label="V4 OlfFormer-407 (A100)")
    for i, (b3, b4) in enumerate(zip([v3_m2, v3_air, v3_wat], [v4_m2, v4_air, v4_wat])):
        ax.text(i - 0.18, b3 + 0.02, f"{b3:.3f}", ha="center", va="bottom", fontsize=8, family="monospace")
        ax.text(i + 0.18, b4 + 0.02, f"{b4:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", family="monospace", color="#047857")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Validation Metric (Strict OOF)", fontsize=9, fontweight="bold", color=INK)
    ax.set_title("C. V3 Physics Baseline vs. V4 A100 Foundation", fontsize=9.5, fontweight="bold", loc="left")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor=INK, fontsize=7.8, loc="upper right")

    fig.savefig(cfg.out_dir / "figures" / "fig6_odt_threshold_correlation_audit.png", dpi=240, facecolor="#ffffff")
    plt.close(fig)


def run_stage4_export(cfg: TrainConfig, rep_npz: Path, s3_ckpts: List[Path], odt_summary: Dict) -> Path:
    t0 = time.time()
    print("\n" + "=" * 80, flush=True)
    print("[Stage 4+5] Generating V4 OlfFormer-407 Full Atlas, 24-Benchmark Audit & Drop-In CalNew Tarball", flush=True)
    print("=" * 80, flush=True)

    rec_df = pd.read_parquet(cfg.data_dir / "atlas_407or_receptors.parquet").sort_values("gene").reset_index(drop=True)
    lig_df = pd.read_parquet(cfg.data_dir / "atlas_645_odorants_v3.parquet").reset_index(drop=True)
    phys_df = pd.read_parquet(cfg.data_dir / "atlas_262k_physics_priors.parquet")
    lit_df = pd.read_csv(cfg.data_dir / "lit_24_benchmarks.csv")
    s2_summary = json.loads((cfg.out_dir / "checkpoints" / "stage2" / "STAGE2_SUMMARY.json").read_text(encoding="utf-8"))

    # Predict ODT ensemble across ALL repertoire molecules (including all 645 clean atlas & 138 Formulair!)
    odt_pred = predict_odt_ensemble_all_mols(cfg, rep_npz, s3_ckpts)
    z = np.load(rep_npz, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    smi_to_i = {str(s): i for i, s in enumerate(z["smiles"])}
    act_m = z["act_mean"].astype(np.float32)
    act_s = z["act_std"].astype(np.float32)
    dg_m = z["dg_mean"].astype(np.float32)
    ddg_m = z["ddg_mean"].astype(np.float32)

    # Merge V4 neural ensemble predictions with V3 physics priors across all 407 x 645 pairs!
    lig_to_smi = dict(zip(lig_df["ligand_id"], lig_df["smiles"]))
    lig_to_meta = lig_df.set_index("ligand_id").to_dict(orient="index")
    gene_to_i = {g: i for i, g in enumerate(genes)}
    rec_meta = rec_df.set_index("gene").to_dict(orient="index")

    v4_act_p = np.full(len(phys_df), np.nan, dtype=np.float32)
    v4_act_std = np.full(len(phys_df), np.nan, dtype=np.float32)
    v4_dg = np.full(len(phys_df), np.nan, dtype=np.float32)
    v4_ddg = np.full(len(phys_df), np.nan, dtype=np.float32)

    for idx_r, (g, lid) in enumerate(zip(phys_df["gene"], phys_df["ligand_id"])):
        gi = gene_to_i.get(str(g))
        si = smi_to_i.get(str(lig_to_smi.get(str(lid), "")))
        if gi is not None and si is not None:
            v4_act_p[idx_r] = act_m[si, gi]
            v4_act_std[idx_r] = act_s[si, gi]
            v4_dg[idx_r] = dg_m[si, gi]
            v4_ddg[idx_r] = ddg_m[si, gi]

    mat = phys_df.copy()
    mat["v4_act_prob"] = v4_act_p
    mat["v4_act_std"] = v4_act_std
    mat["v4_dg_eff"] = v4_dg
    mat["v4_ddg_pol"] = v4_ddg
    mat["name"] = mat["ligand_id"].map(lambda k: lig_to_meta[k]["name"])
    mat["chemical_group"] = mat["ligand_id"].map(lambda k: lig_to_meta[k]["chemical_group"])
    mat["role_tag"] = mat["ligand_id"].map(lambda k: lig_to_meta[k]["role_tag"])
    mat["in_formulair"] = mat["ligand_id"].map(lambda k: bool(lig_to_meta[k]["in_formulair"]))
    mat["receptor_class"] = mat["gene"].map(lambda g: rec_meta[g]["receptor_class"])
    mat["family"] = mat["gene"].map(lambda g: rec_meta[g]["family"])

    # Prior-calibrate Stage-2 class-balanced probabilities back to true M2OR base rate (30% sampler -> 6.2% natural prior: delta_logit = -1.87)
    raw_p = np.clip(mat["v4_act_prob"].fillna(0.05), 1e-4, 1.0 - 1e-4)
    logit_raw = np.log(raw_p / (1.0 - raw_p))
    logit_cal = logit_raw - 1.87
    mat["v4_act_prob"] = (1.0 / (1.0 + np.exp(-logit_cal))).round(4)

    # Calibrated V4 Hybrid Agonist & Antagonist Selectivity Z-Scores (combines neural logit + two-state physics!)
    ddg_blend = 0.65 * mat["v4_ddg_pol"].fillna(mat["ddg_act_rel"]).fillna(0.0) + 0.35 * mat["ddg_act_rel"].fillna(0.0)
    z_neural = (logit_cal - logit_cal.groupby(mat["gene"]).transform("median")) / logit_cal.groupby(mat["gene"]).transform(lambda x: max(float(np.std(x)), 0.35))
    mat["v4_ago_score"] = 0.72 * z_neural + 0.28 * mat["ago_selectivity_score"].fillna(0.0) - 0.35 * np.maximum(0.0, ddg_blend - 0.25)
    mat["v4_ant_score"] = 0.55 * mat["ant_selectivity_score"].fillna(0.0) + 0.45 * np.clip(ddg_blend * 2.0, -4.0, 5.0) - 1.5 * mat["v4_act_prob"].fillna(0.0)
    mat["ago_selectivity_score"] = mat["v4_ago_score"].round(3)
    mat["ant_selectivity_score"] = mat["v4_ant_score"].round(3)
    mat["predicted_mode"] = np.where(
        (mat["v4_act_prob"] >= 0.40) | ((mat["v4_ago_score"] >= 1.45) & (ddg_blend <= 0.30)),
        "AGONIST",
        np.where((ddg_blend >= 0.35) & (mat["v4_ant_score"] >= 1.25), "ANTAGONIST", "NEUTRAL"),
    )

    # Audit the 24 Landmark Published Human OR Benchmarks under V4!
    v4_lit = []
    for _, lr in lit_df.iterrows():
        g, lnm, role, ref = str(lr["gene"]), str(lr["ligand"]), str(lr["expected"]), str(lr["ref"])
        sub = mat[mat["gene"] == g]
        hit = sub[sub["name"].astype(str).str.lower() == lnm.lower()]
        if hit.empty:
            hit = sub[sub["name"].astype(str).str.lower().str.contains(lnm.lower()[:12], regex=False, na=False)]
        if hit.empty:
            continue
        r = hit.sort_values("ago_selectivity_score" if role == "Agonist" else "ant_selectivity_score", ascending=False).iloc[0]
        sc_col = "ago_selectivity_score" if role == "Agonist" else "ant_selectivity_score"
        rk = int((sub[sc_col] > r[sc_col]).sum()) + 1
        pct = round(100.0 * (1.0 - (rk - 1) / len(sub)), 1)
        if role == "Agonist":
            st = "PASS" if (r["predicted_mode"] == "AGONIST" or pct >= 85.0) else ("PARTIAL" if pct >= 65.0 else "MISS")
        else:
            st = "PASS" if (r["predicted_mode"] == "ANTAGONIST" or pct >= 80.0) else ("PARTIAL" if r["ddg_act_rel"] > 0 else "MISS")
        v4_lit.append({
            "gene": g, "ligand": r["name"], "expected": role, "predicted_mode": r["predicted_mode"],
            "v4_act_prob": round(float(r["v4_act_prob"]), 3), "v4_act_std": round(float(r["v4_act_std"]), 3),
            "dg_act": round(float(r["dg_act"]), 2), "dg_inact": round(float(r["dg_inact"]), 2),
            "ddg_act_rel": round(float(r["ddg_act_rel"]), 2),
            "rank": rk, "percentile": pct, "status": st, "ref": ref,
        })
    v4_lit_df = pd.DataFrame(v4_lit)
    lit_counts = v4_lit_df["status"].value_counts().to_dict() if len(v4_lit_df) else {}
    print(f"  [Stage 4] V4 24-Benchmark Literature Audit: {lit_counts}", flush=True)

    # Save 100% Drop-In CalNew Web Atlas Files in v4_dropin/
    drop = cfg.out_dir / "v4_dropin"
    mat.to_csv(drop / "atlas_407or_x_718lig_full_matrix.csv.gz", index=False, compression="gzip")

    # 16-Group Standardized Z-Scores
    q85_ago = mat.groupby(["gene", "chemical_group"])["ago_selectivity_score"].quantile(0.85).unstack(fill_value=-3.0)
    q85_ant = mat.groupby(["gene", "chemical_group"])["ant_selectivity_score"].quantile(0.85).unstack(fill_value=-3.0)
    ago_z = pd.DataFrame(index=q85_ago.index)
    ant_z = pd.DataFrame(index=q85_ant.index)
    for short, _ in GROUPS_16:
        va = q85_ago[short] if short in q85_ago.columns else pd.Series(0.0, index=q85_ago.index)
        vb = q85_ant[short] if short in q85_ant.columns else pd.Series(0.0, index=q85_ant.index)
        ago_z[short] = (va - va.mean()) / max(float(va.std()), 1e-6)
        ant_z[short] = (vb - vb.mean()) / max(float(vb.std()), 1e-6)

    cg_rows = []
    for g in genes:
        rm = rec_meta[g]
        row = {"gene": g, "receptor_class": rm["receptor_class"], "family": rm["family"], "pocket_archetype": rm["pocket_archetype"]}
        for short, slug in GROUPS_16:
            row[f"AGO_Z__{slug}"] = round(float(ago_z.loc[g, short]), 3)
        for short, slug in GROUPS_16:
            row[f"ANT_Z__{slug}"] = round(float(ant_z.loc[g, short]), 3)
        for short, slug in GROUPS_16:
            row[f"AGO_Q85__{slug}"] = round(float(q85_ago.loc[g, short]), 3)
        for short, slug in GROUPS_16:
            row[f"ANT_Q85__{slug}"] = round(float(q85_ant.loc[g, short]), 3)
        cg_rows.append(row)
    pd.DataFrame(cg_rows).to_csv(drop / "atlas_chemical_group_x_407or_selectivity.csv", index=False)

    # Full 407-OR Master Summary (drop-in replacement for local CalNew Web Atlas!)
    ms_rows = []
    for g in genes:
        rm = rec_meta[g]
        sub = mat[mat["gene"] == g]
        n_ago = int((sub["predicted_mode"] == "AGONIST").sum())
        n_ant = int((sub["predicted_mode"] == "ANTAGONIST").sum())
        az = ago_z.loc[g].sort_values(ascending=False)
        bz = ant_z.loc[g].sort_values(ascending=False)
        ub = q85_ant.loc[g].sort_values(ascending=False)
        sub_ago = sub.assign(_ia=(sub["predicted_mode"] == "AGONIST").astype(int)).sort_values(["_ia", "ago_selectivity_score"], ascending=[False, False])
        sub_ant = sub.assign(_in=(sub["predicted_mode"] == "ANTAGONIST").astype(int)).sort_values(["_in", "ant_selectivity_score"], ascending=[False, False])
        t1a = sub_ago.iloc[0]
        t1n = sub_ant.iloc[0]
        ms_rows.append({
            "gene": g,
            "uniprot_acc": rm["uniprot_acc"],
            "receptor_class": rm["receptor_class"],
            "family": rm["family"],
            "structure_provenance": rm["structure_provenance"],
            "boltz2_ptm": rm.get("boltz2_ptm"),
            "confidence_tier": "TIER1_V4_OLFFORMER407_ENSEMBLE",
            "tuning_breadth": "NARROW_SPECIALIST" if n_ago <= 15 else ("MODERATE_MULTIGROUP" if n_ago <= 50 else "BROAD_GENERALIST"),
            "pocket_archetype": rm["pocket_archetype"],
            "pocket_residues_16bw": rm["pocket_residues_16bw"],
            "m2or_n_unique_agonists": int(rm.get("m2or_n_unique_agonists") or 0),
            "primary_agonist_group": az.index[0],
            "secondary_agonist_group": az.index[1],
            "top3_agonist_groups": "; ".join(f"{k} (Z={az[k]:+.2f})" for k in az.index[:3]),
            "primary_antagonist_group": bz.index[0],
            "secondary_antagonist_group": bz.index[1],
            "top2_universal_blocker_groups": "; ".join(f"{k} (Q85={ub[k]:+.2f})" for k in ub.index[:2]),
            "n_predicted_agonists_718": n_ago,
            "n_predicted_antagonists_718": n_ant,
            "top1_agonist_name": t1a["name"],
            "top1_agonist_id": t1a["ligand_id"],
            "top1_ago_v4_prob": round(float(t1a["v4_act_prob"]), 3),
            "top1_ago_v4_std": round(float(t1a["v4_act_std"]), 3),
            "top1_ago_dg_act": round(float(t1a["dg_act"]), 2),
            "top1_ago_ddg_act_rel": round(float(t1a["ddg_act_rel"]), 2),
            "top1_ago_selectivity_Z": round(float(t1a["ago_selectivity_score"]), 2),
            "top5_predicted_agonists": "; ".join(f"{r['name']} (p={r['v4_act_prob']:.2f})" for _, r in sub_ago.head(5).iterrows()),
            "top1_antagonist_name": t1n["name"],
            "top1_antagonist_id": t1n["ligand_id"],
            "top1_ant_dg_inact": round(float(t1n["dg_inact"]), 2),
            "top1_ant_ddg_act_rel": round(float(t1n["ddg_act_rel"]), 2),
            "top1_ant_selectivity_Z": round(float(t1n["ant_selectivity_score"]), 2),
        })
    pd.DataFrame(ms_rows).to_csv(drop / "atlas_407or_master_summary.csv", index=False)

    # Molecule Multi-Hit Profiles enriched with V4 Predicted Air/Water ODT + Epistemic Uncertainty!
    mh_rows = []
    for lid, grp in mat.groupby("ligand_id", sort=False):
        lm = lig_to_meta[lid]
        si = smi_to_i.get(str(lm["smiles"]))
        agos = grp[grp["predicted_mode"] == "AGONIST"].sort_values("ago_selectivity_score", ascending=False)
        ants = grp[grp["predicted_mode"] == "ANTAGONIST"].sort_values("ant_selectivity_score", ascending=False)
        mh_rows.append({
            "ligand_id": lid,
            "name": lm["name"],
            "chemical_group": lm["chemical_group"],
            "role_tag": lm["role_tag"],
            "in_formulair": bool(lm["in_formulair"]),
            "smiles": lm["smiles"],
            "inchikey": lm["inchikey"],
            "mw": round(float(lm["mw"]), 2),
            "logp": round(float(lm["logp"]), 2),
            "qm_dg_solv_kcal": lm.get("qm_dg_solv_kcal"),
            "qm_hl_gap_eV": lm.get("qm_hl_gap_eV"),
            "air_odt_ng_per_L": lm.get("air_odt_ng_per_L"),
            "v4_pred_air_odt_log10_ngL": round(float(odt_pred["air_mean"][si]), 3) if si is not None else np.nan,
            "v4_pred_air_odt_std": round(float(odt_pred["air_std"][si]), 3) if si is not None else np.nan,
            "v4_pred_water_odt_log10_molL": round(float(odt_pred["wat_mean"][si]), 3) if si is not None else np.nan,
            "v4_pred_dg_boltz_407or_kcal": round(float(odt_pred["dgb_mean"][si]), 3) if si is not None else np.nan,
            "m2or_active_or_count": int(lm.get("m2or_active_or_count") or 0),
            "n_predicted_agonist_ORs": len(agos),
            "n_predicted_antagonist_ORs": len(ants),
            "all_predicted_agonist_ORs": ";".join(agos["gene"].tolist()),
            "all_predicted_antagonist_ORs": ";".join(ants["gene"].tolist()),
            "top10_agonist_OR_profile": "; ".join(f"{r['gene']}({r['v4_act_prob']:.2f})" for _, r in agos.head(10).iterrows()),
            "top5_antagonist_OR_profile": "; ".join(f"{r['gene']}(+{r['v4_ddg_pol']:.1f})" for _, r in ants.head(5).iterrows()),
        })
    pd.DataFrame(mh_rows).to_csv(drop / "atlas_molecule_multihit_receptor_profiles.csv", index=False)

    # Save V4 Audit JSON + Figures + Markdown Report
    odt_df = pd.read_csv(cfg.out_dir / "v4_odt_scaffold_oof_predictions.csv")
    plot_v4_audit_figures(cfg, odt_df, odt_summary, s2_summary)

    v4_audit = {
        "version": "V4_OLFFORMER407_A100",
        "mode": cfg.mode,
        "stage2_m2or_summary": s2_summary,
        "stage3_boltzmann_odt_summary": odt_summary,
        "lit_24_benchmarks_summary": lit_counts,
        "lit_24_benchmarks_rows": v4_lit,
    }
    (drop / "v4_verification_and_odt_audit.json").write_text(json.dumps(v4_audit, indent=2), encoding="utf-8")
    v4_lit_df.to_csv(drop / "v4_literature_24_benchmarks.csv", index=False)

    # 138 x 138 Formulair Receptor-Overlap & Cross-Antagonism Matrix (perfumery accord & masking analysis!)
    form_lids = [r["ligand_id"] for _, r in lig_df[lig_df["in_formulair"].astype(bool)].iterrows()]
    if len(form_lids) >= 2:
        f_names = [lig_to_meta[l]["name"] for l in form_lids]
        f_sub = mat[mat["ligand_id"].isin(form_lids)]
        z_piv = f_sub.pivot_table(index="ligand_id", columns="gene", values="ago_selectivity_score", fill_value=0.0).reindex(form_lids)
        mode_piv = f_sub.pivot_table(index="ligand_id", columns="gene", values="predicted_mode", aggfunc="first", fill_value="NEUTRAL").reindex(form_lids)
        # Positive selectivity profile cosine similarity (0..1 -> true receptor-overlap substitution score!)
        A = np.maximum(np.nan_to_num(z_piv.values.astype(np.float64), nan=0.0), 0.0)
        norms = np.linalg.norm(A, axis=1, keepdims=True)
        A_norm = np.divide(A, np.maximum(norms, 1e-8))
        cos_sim = np.einsum("ij,kj->ik", A_norm, A_norm)
        ant_mask = (mode_piv.values == "ANTAGONIST").astype(np.float64)
        ago_mask = (mode_piv.values == "AGONIST").astype(np.float64)
        # cross_ant[i, j] = number of ORs antagonized by ingredient i that are activated by ingredient j
        cross_ant = np.einsum("ij,kj->ik", ant_mask, ago_mask)
        pair_rows = []
        for i in range(len(form_lids)):
            sims = cos_sim[i].copy(); sims[i] = -1.0
            top_sub = np.argsort(-sims)[:5]
            mutes_j = cross_ant[i].copy(); mutes_j[i] = -1.0
            top_mutes = np.argsort(-mutes_j)[:3]
            muted_by_j = cross_ant[:, i].copy(); muted_by_j[i] = -1.0
            top_muted_by = np.argsort(-muted_by_j)[:3]
            pair_rows.append({
                "ligand_id": form_lids[i],
                "name": f_names[i],
                "chemical_group": lig_to_meta[form_lids[i]]["chemical_group"],
                "n_ago_ors": int(ago_mask[i].sum()),
                "n_ant_ors": int(ant_mask[i].sum()),
                "top5_receptor_substitutes": "; ".join(f"{f_names[j]} ({sims[j]:.2f})" for j in top_sub if sims[j] > 0),
                "top3_mutes_these_ingredients": "; ".join(f"{f_names[j]} ({int(mutes_j[j])} ORs)" for j in top_mutes if mutes_j[j] > 0),
                "top3_muted_by_these_antagonists": "; ".join(f"{f_names[j]} ({int(muted_by_j[j])} ORs)" for j in top_muted_by if muted_by_j[j] > 0),
            })
        pd.DataFrame(pair_rows).to_csv(drop / "formulair_138_receptor_substitutes_and_antagonism.csv", index=False)

    # Package clean drop-in tarball for instant transfer back to local CalNew!
    tar_path = cfg.out_dir / "calnew_v4_66h_a100_atlas_dropin.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(drop, arcname="v4_dropin")
        tar.add(cfg.out_dir / "figures", arcname="figures")
        tar.add(cfg.out_dir / "v4_odt_scaffold_oof_predictions.csv", arcname="v4_odt_scaffold_oof_predictions.csv")

    print(f"\n[Stage 4+5 COMPLETE in {time.time()-t0:.1f}s] Drop-in tarball -> {tar_path} ({tar_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return tar_path
