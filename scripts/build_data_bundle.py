#!/usr/bin/env python3
"""Compile the compact (~15-20 MB), 100% self-contained OlfFormer-407 A100 training data bundle
from local CalNew experimental datasets + V3 Clean Smellable & Formulair 407-OR Atlas.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

CALNEW = Path("/Users/alexanderkluge/Documents/Obsidian Vault/CalNew")
DATA_SRC = CALNEW / "Datasets "
ATLAS_DIR = CALNEW / "olfactory-docking" / "human_407or_atlas"
FINAL_DIR = ATLAS_DIR / "final_atlas"
V3_DIR = ATLAS_DIR / "v3_clean_audit"
OUT_DIR = CALNEW / "olfformer-407-a100" / "data_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AA3_TO_IDX = {
    "ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4, "GLY": 5, "HIS": 6, "ILE": 7,
    "LYS": 8, "LEU": 9, "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13, "ARG": 14,
    "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19,
}
BW16_LIST = [
    "3.32", "3.33", "3.36", "3.37", "4.53", "4.56", "4.57", "45.52",
    "5.42", "5.43", "5.46", "5.47", "6.48", "6.51", "6.55", "7.42",
]
BW16_TO_IDX = {b: i + 1 for i, b in enumerate(BW16_LIST)}  # 0 = non-16BW pocket neighbor


def parse_bw_map(bw_str: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not isinstance(bw_str, str):
        return out
    for tok in bw_str.split(";"):
        if ":" not in tok:
            continue
        bw, res = tok.split(":", 1)
        m = re.match(r"[A-Z]{3}(\d+)", res.strip())
        if m:
            out[int(m.group(1))] = bw.strip()
    return out


def extract_pocket_3d(pdb_path: Path, cx: float, cy: float, cz: float, bw_map: Dict[int, str], max_res: int = 40):
    """Extract the 40 closest orthosteric pocket residues (C-alpha, C-beta/sidechain centroid,
    residue identity, 16-BW index, and heavy-atom count) relative to pocket center (cx, cy, cz).
    """
    center = np.array([cx, cy, cz], dtype=np.float32)
    res_atoms: Dict[int, Dict[str, object]] = {}
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        aname = ln[12:16].strip()
        rname = ln[17:20].strip().upper()
        if rname not in AA3_TO_IDX:
            continue
        try:
            rseq = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float32)
        except ValueError:
            continue
        rec = res_atoms.setdefault(rseq, {"rname": rname, "ca": None, "cb": None, "sc": [], "all": []})
        rec["all"].append(xyz)
        if aname == "CA":
            rec["ca"] = xyz
        elif aname == "CB":
            rec["cb"] = xyz
        elif aname not in ("N", "C", "O", "OXT") and not aname.startswith("H"):
            rec["sc"].append(xyz)

    entries = []
    for rseq, d in res_atoms.items():
        ca = d["ca"] if d["ca"] is not None else np.mean(d["all"], axis=0)
        sc = d["cb"] if d["cb"] is not None else (np.mean(d["sc"], axis=0) if d["sc"] else ca)
        dist = float(np.linalg.norm(sc - center))
        is_bw = 1 if rseq in bw_map else 0
        # Always include all 16-BW residues + closest pocket wall residues
        sort_key = (0 if is_bw else 1, dist)
        entries.append((sort_key, rseq, AA3_TO_IDX[d["rname"]], BW16_TO_IDX.get(bw_map.get(rseq, ""), 0), ca - center, sc - center))

    entries.sort(key=lambda x: x[0])
    chosen = entries[:max_res]

    aa_idx = np.full(max_res, 20, dtype=np.int16)   # 20 = pad
    bw_idx = np.zeros(max_res, dtype=np.int16)
    res_num = np.zeros(max_res, dtype=np.int16)
    ca_xyz = np.zeros((max_res, 3), dtype=np.float32)
    sc_xyz = np.zeros((max_res, 3), dtype=np.float32)
    mask = np.zeros(max_res, dtype=np.uint8)

    for i, (_, rseq, aa, bw, ca, sc) in enumerate(chosen):
        aa_idx[i] = aa
        bw_idx[i] = bw
        res_num[i] = rseq
        ca_xyz[i] = ca
        sc_xyz[i] = sc
        mask[i] = 1
    return aa_idx, bw_idx, res_num, ca_xyz, sc_xyz, mask


def parse_pec50(param: str, val, unit: str) -> float:
    if str(param).lower() != "ec50":
        return float("nan")
    try:
        v = float(val)
    except (TypeError, ValueError):
        return float("nan")
    u = str(unit).strip().lower()
    if u == "log(m)":
        if -12.0 <= v <= -1.0:
            return -v
        return float("nan")
    if v <= 0:
        return float("nan")
    if u in ("um", "µm"):
        return -math.log10(v * 1e-6)
    if u == "nm":
        return -math.log10(v * 1e-9)
    if u == "mm":
        return -math.log10(v * 1e-3)
    if u == "m":
        return -math.log10(v)
    return float("nan")


def main():
    t0 = time.time()
    print("=== Building Compact OlfFormer-407 A100 Data Bundle ===", flush=True)

    # 1. 407 Human OR Receptors (sequences + 16-BW + provenance + geometry)
    inv = pd.read_csv(ATLAS_DIR / "receptors_407_two_state_inventory.csv")
    master = pd.read_csv(FINAL_DIR / "atlas_407or_master_summary.csv")
    up = pd.read_csv(DATA_SRC / "receptors/uniprot_olfactory_receptor_sequences/uniprot_human_olfactory_receptors.tsv", sep="\t")
    acc_to_seq = dict(zip(up["Entry"].astype(str), up["Sequence"].astype(str)))

    rec_df = inv.merge(
        master[[
            "gene", "structure_provenance", "boltz2_ptm", "confidence_tier",
            "primary_agonist_group", "primary_antagonist_group",
            "top1_ago_openmm_prmsd_A", "top1_ago_openmm_dE_mmgbsa",
        ]],
        on="gene", how="left",
    )
    rec_df["sequence"] = rec_df["uniprot_acc"].astype(str).map(acc_to_seq)
    assert rec_df["sequence"].notna().all(), "Missing UniProt sequences!"
    keep_rec = [
        "gene", "uniprot_acc", "receptor_class", "family", "seq_len", "sequence",
        "pocket_archetype", "pocket_residues_16bw", "structure_provenance", "boltz2_ptm",
        "n_small_gly_ala", "n_aromatic", "n_polar_donor", "n_acidic", "n_basic",
        "n_metal_his_cys_met", "n_hydrophobic", "active_pocket_rg",
        "active_tm3_tm6_A", "inactive_tm3_tm6_A", "primary_agonist_group",
        "primary_antagonist_group", "m2or_n_unique_agonists",
    ]
    rec_out = rec_df[[c for c in keep_rec if c in rec_df.columns]].sort_values("gene").reset_index(drop=True)
    rec_out.to_parquet(OUT_DIR / "atlas_407or_receptors.parquet", index=False, compression="zstd")
    print(f"  [1/9] atlas_407or_receptors.parquet: {len(rec_out)} ORs", flush=True)

    # 2. Extract exact 3D Active & Inactive Orthosteric Pocket Graphs for ALL 407 human ORs (814 structures -> ~1.5 MB!)
    jobs = pd.read_csv(ATLAS_DIR / "openmm_jobs_814.csv")
    b2 = pd.read_csv(ATLAS_DIR / "boltz2_98or_qc_summary.csv").set_index("gene")
    inv_idx = inv.set_index("gene")
    jobs_map = {(str(r["gene"]), str(r["state"])): str(r["prot_pdb"]) for _, r in jobs.iterrows()}

    genes = rec_out["gene"].tolist()
    n_g, max_r = len(genes), 40
    act_aa = np.zeros((n_g, max_r), dtype=np.int16)
    act_bw = np.zeros((n_g, max_r), dtype=np.int16)
    act_rseq = np.zeros((n_g, max_r), dtype=np.int16)
    act_ca = np.zeros((n_g, max_r, 3), dtype=np.float32)
    act_sc = np.zeros((n_g, max_r, 3), dtype=np.float32)
    act_msk = np.zeros((n_g, max_r), dtype=np.uint8)

    in_aa = np.zeros((n_g, max_r), dtype=np.int16)
    in_bw = np.zeros((n_g, max_r), dtype=np.int16)
    in_rseq = np.zeros((n_g, max_r), dtype=np.int16)
    in_ca = np.zeros((n_g, max_r, 3), dtype=np.float32)
    in_sc = np.zeros((n_g, max_r, 3), dtype=np.float32)
    in_msk = np.zeros((n_g, max_r), dtype=np.uint8)

    for gi, g in enumerate(genes):
        ir = inv_idx.loc[g]
        bw_m = parse_bw_map(str(ir["pocket_residues_16bw"]))
        is_af3 = str(ir["af3_both_states"]).lower() == "true"
        has_b2 = g in b2.index

        act_pdb = Path(jobs_map.get((g, "active"), str(ir["active_pdb"])))
        in_pdb = Path(jobs_map.get((g, "inactive"), str(ir["inactive_pdb"])))
        if is_af3 and pd.notna(ir.get("af3_active_cx")):
            acx, acy, acz = float(ir["af3_active_cx"]), float(ir["af3_active_cy"]), float(ir["af3_active_cz"])
        elif has_b2:
            acx, acy, acz = float(b2.loc[g, "boltz2_cx"]), float(b2.loc[g, "boltz2_cy"]), float(b2.loc[g, "boltz2_cz"])
        else:
            acx, acy, acz = float(ir["active_cx"]), float(ir["active_cy"]), float(ir["active_cz"])

        if is_af3 and pd.notna(ir.get("af3_inactive_cx")):
            icx, icy, icz = float(ir["af3_inactive_cx"]), float(ir["af3_inactive_cy"]), float(ir["af3_inactive_cz"])
        else:
            icx, icy, icz = float(ir["inactive_cx"]), float(ir["inactive_cy"]), float(ir["inactive_cz"])

        act_aa[gi], act_bw[gi], act_rseq[gi], act_ca[gi], act_sc[gi], act_msk[gi] = extract_pocket_3d(act_pdb, acx, acy, acz, bw_m, max_r)
        in_aa[gi], in_bw[gi], in_rseq[gi], in_ca[gi], in_sc[gi], in_msk[gi] = extract_pocket_3d(in_pdb, icx, icy, icz, bw_m, max_r)

    np.savez_compressed(
        OUT_DIR / "atlas_814_pockets_3d.npz",
        genes=np.array(genes),
        act_aa=act_aa, act_bw=act_bw, act_rseq=act_rseq, act_ca=act_ca, act_sc=act_sc, act_mask=act_msk,
        in_aa=in_aa, in_bw=in_bw, in_rseq=in_rseq, in_ca=in_ca, in_sc=in_sc, in_mask=in_msk,
    )
    print(f"  [2/9] atlas_814_pockets_3d.npz: {n_g} ORs x 2 states x {max_r} residues", flush=True)

    # 3. Clean 645 Smellable Odorants (138/138 Formulair + GFN2-xTB QM)
    lig_all = pd.read_csv(ATLAS_DIR / "probe_library_master_v1_r2_r3.csv")
    lig_clean = lig_all[lig_all["is_smellable_odorant"].astype(bool)].copy().reset_index(drop=True)
    keep_lig = [
        "ligand_id", "name", "chemical_group", "role_tag", "in_formulair", "smiles", "inchikey",
        "mw", "n_heavy", "logp", "tpsa", "n_rot", "n_hbd", "n_hba", "fsp3", "n_rings",
        "t_s_rot_kcal", "hansch_transport", "qm_dg_solv_kcal", "qm_hl_gap_eV", "qm_sum_q_het",
        "m2or_active_or_count", "air_odt_ng_per_L",
    ]
    lig_clean[[c for c in keep_lig if c in lig_clean.columns]].to_parquet(
        OUT_DIR / "atlas_645_odorants_v3.parquet", index=False, compression="zstd"
    )
    print(f"  [3/9] atlas_645_odorants_v3.parquet: {len(lig_clean)} odorants ({int(lig_clean['in_formulair'].sum())} Formulair)", flush=True)

    # 4. Full 407x645 Two-State Docking & Campaign-90 Physics Matrix (262,515 pairs)
    mat = pd.read_csv(FINAL_DIR / "atlas_407or_x_718lig_full_matrix.csv.gz")
    mat_cols = [
        "gene", "ligand_id", "inchikey", "dg_act", "dg_inact", "ddg_act_raw", "ddg_act_rel",
        "act_dist_A", "inact_dist_A", "G_ago_core", "G_ant_core", "G_c90_potency",
        "ago_selectivity_score", "ant_selectivity_score", "predicted_mode",
    ]
    mat_out = mat[[c for c in mat_cols if c in mat.columns]].copy()
    for fc in ["dg_act", "dg_inact", "ddg_act_raw", "ddg_act_rel", "act_dist_A", "inact_dist_A", "G_ago_core", "G_ant_core", "G_c90_potency", "ago_selectivity_score", "ant_selectivity_score"]:
        if fc in mat_out.columns:
            mat_out[fc] = pd.to_numeric(mat_out[fc], errors="coerce").astype(np.float32)
    mat_out.to_parquet(OUT_DIR / "atlas_262k_physics_priors.parquet", index=False, compression="zstd")
    print(f"  [4/9] atlas_262k_physics_priors.parquet: {len(mat_out):,} pairs", flush=True)

    # 5. Complete Resolved & Sample-Weighted M2OR Experimental Dataset (46,563 pairs: Human + Mouse + 306 Mutants + pEC50!)
    ms_dir = DATA_SRC / "molecules_perception/chithrananda_2024_microsoft_olfaction/data/datasets"
    sw = pd.read_csv(ms_dir / "M2OR_sample_weights_pairs.csv", sep=";", low_memory=False)
    sq = pd.read_csv(ms_dir / "M2OR/seqs_with_annotations.csv", sep=";", low_memory=False)
    sw = sw.merge(
        sq[["seq_id", "Mutation", "Uniprot ID", "gene_id"]].drop_duplicates("seq_id"),
        on="seq_id", how="left",
    )

    # Compute exact RDKit IK14 for every unique M2OR SMILES (~600 unique -> <0.3s)
    uniq_smi = sw["canonicalSMILES"].dropna().unique().tolist()
    smi_to_ik14: Dict[str, str] = {}
    for smi in uniq_smi:
        m = Chem.MolFromSmiles(str(smi))
        if m is not None:
            try:
                smi_to_ik14[smi] = inchi.MolToInchiKey(m)[:14]
            except Exception:
                smi_to_ik14[smi] = ""
    sw["ik14"] = sw["canonicalSMILES"].map(smi_to_ik14).fillna("")

    # Extract quantitative pEC50 from raw M2OR_20230428.csv keyed by (Uniprot ID, ik14)
    m2_raw = pd.read_csv(DATA_SRC / "receptors/lalis_2024_M2OR/github_main/M2OR_20230428.csv", sep=";", low_memory=False)
    m2_raw["pec50"] = [parse_pec50(p, v, u) for p, v, u in zip(m2_raw["Parameter"], m2_raw["Value"], m2_raw["Unit"])]
    m2_ec = m2_raw[m2_raw["pec50"].notna() & m2_raw["Uniprot ID"].notna() & m2_raw["InChI Key"].notna()].copy()
    m2_ec["ik14"] = m2_ec["InChI Key"].astype(str).str[:14]
    ec_map = m2_ec.groupby(["Uniprot ID", "ik14"])["pec50"].median().to_dict()
    sw["pec50"] = [ec_map.get((str(u), str(ik)), float("nan")) for u, ik in zip(sw["Uniprot ID"], sw["ik14"])]

    # Map to canonical 407 human OR gene symbols & species
    acc_to_gene = dict(zip(rec_out["uniprot_acc"].astype(str), rec_out["gene"].astype(str)))
    seq_to_gene = dict(zip(rec_out["sequence"].astype(str), rec_out["gene"].astype(str)))
    gene_set = set(rec_out["gene"].astype(str))
    sw["atlas_gene"] = sw["Uniprot ID"].astype(str).map(acc_to_gene)
    miss_g = sw["atlas_gene"].isna()
    sw.loc[miss_g, "atlas_gene"] = sw.loc[miss_g, "gene_id"].astype(str).where(sw.loc[miss_g, "gene_id"].astype(str).isin(gene_set))
    miss_g2 = sw["atlas_gene"].isna()
    sw.loc[miss_g2, "atlas_gene"] = sw.loc[miss_g2, "mutated_Sequence"].astype(str).map(seq_to_gene)

    sp_map = m2_raw.dropna(subset=["Uniprot ID", "species"]).drop_duplicates("Uniprot ID").set_index("Uniprot ID")["species"].to_dict()
    sw["species"] = sw["Uniprot ID"].astype(str).map(sp_map).fillna("unknown")
    sw["is_human"] = ((sw["species"].str.lower() == "homo sapiens") | sw["atlas_gene"].notna()).astype(np.int8)
    sw["is_mutant"] = sw["Mutation"].notna().astype(np.int8)
    sw["responsive"] = pd.to_numeric(sw["Responsive"], errors="coerce").fillna(0).astype(np.int8)

    m2_out = sw[[
        "mol_id", "seq_id", "species", "is_human", "is_mutant", "Mutation", "gene_id", "Uniprot ID",
        "atlas_gene", "mutated_Sequence", "canonicalSMILES", "ik14", "_DataQuality",
        "sample_weight", "pec50", "responsive",
    ]].rename(columns={
        "Mutation": "mutation", "gene_id": "gene_raw", "Uniprot ID": "uniprot_id",
        "mutated_Sequence": "sequence", "canonicalSMILES": "smiles", "_DataQuality": "data_quality",
    }).reset_index(drop=True)
    m2_out["sample_weight"] = pd.to_numeric(m2_out["sample_weight"], errors="coerce").fillna(1.0).astype(np.float32)
    m2_out["pec50"] = pd.to_numeric(m2_out["pec50"], errors="coerce").astype(np.float32)
    m2_out.to_parquet(OUT_DIR / "m2or_clean_46k.parquet", index=False, compression="zstd")
    print(
        f"  [5/9] m2or_clean_46k.parquet: {len(m2_out):,} pairs "
        f"(human={int(m2_out['is_human'].sum()):,}, atlas_407={int(m2_out['atlas_gene'].notna().sum()):,}, "
        f"pos={int(m2_out['responsive'].sum()):,}, mutants={int(m2_out['is_mutant'].sum()):,}, "
        f"pEC50={int(m2_out['pec50'].notna().sum()):,}, uniq_seqs={m2_out['seq_id'].nunique()}, uniq_mols={m2_out['mol_id'].nunique()})",
        flush=True,
    )

    # 6. GoodScents + Leffingwell 4,983 Molecules x 138 Odor Percepts
    gs = pd.read_csv(DATA_SRC / "molecules_perception/satarifard_2026_DREAM_mixtures/Training_Dataset/curated_GS_LF_merged_4983.csv")
    gs = gs[gs["nonStereoSMILES"].notna()].copy().reset_index(drop=True)
    label_cols = [c for c in gs.columns if c not in ("nonStereoSMILES", "descriptors")]
    for c in label_cols:
        gs[c] = pd.to_numeric(gs[c], errors="coerce").fillna(0).astype(np.int8)
    gs = gs.rename(columns={"nonStereoSMILES": "smiles"})[["smiles"] + label_cols]
    gs.to_parquet(OUT_DIR / "gs_lf_4983_percepts.parquet", index=False, compression="zstd")
    print(f"  [6/9] gs_lf_4983_percepts.parquet: {len(gs):,} mols x {len(label_cols)} notes", flush=True)

    # 7. Quantitative Human Odor Thresholds Master (Air ODT, Water ODT, Kaw, pEC50 + Hou 2026!)
    qt = pd.read_csv(DATA_SRC / "thresholds_physchem/general_odorants_master_potency/general_odorants_quantitative_thresholds.csv")
    qt = qt[qt["SMILES"].notna()].copy()
    qt["ik14"] = qt["InChIKey"].astype(str).str[:14]
    keep_qt = [
        "ik14", "InChIKey", "Name", "SMILES", "Air_ODT_ng_per_L", "Air_ODT_log10_ng_per_L",
        "Air_ODT_n_sources", "Water_ODT_log10_mol_L", "Exp_Log10_Kaw",
        "Exp_S0_Headspace_log10_ppbv", "Exp_Log_Air_Mucus", "Human_OR_Max_pEC50",
    ]
    qt_out = qt[[c for c in keep_qt if c in qt.columns]].drop_duplicates("ik14").reset_index(drop=True)
    # Tag Formulair membership & atlas chemical_group
    ik_to_form = dict(zip(lig_clean["inchikey"].astype(str).str[:14], lig_clean["in_formulair"].astype(bool)))
    ik_to_grp = dict(zip(lig_clean["inchikey"].astype(str).str[:14], lig_clean["chemical_group"].astype(str)))
    qt_out["in_formulair"] = qt_out["ik14"].map(ik_to_form).fillna(False).astype(bool)
    qt_out["chemical_group"] = qt_out["ik14"].map(ik_to_grp).fillna("General_Odorant")
    qt_out.to_parquet(OUT_DIR / "thresholds_master_1861.parquet", index=False, compression="zstd")
    print(
        f"  [7/9] thresholds_master_1861.parquet: {len(qt_out):,} mols "
        f"(Air={int(qt_out['Air_ODT_log10_ng_per_L'].notna().sum())}, "
        f"Water={int(qt_out['Water_ODT_log10_mol_L'].notna().sum())}, "
        f"Kaw={int(qt_out['Exp_Log10_Kaw'].notna().sum())})",
        flush=True,
    )

    # 8. Mayhew 2022 PNAS 107k Odorability Pretraining Corpus
    mh = pd.read_csv(DATA_SRC / "thresholds_physchem/fichtelmann_2026_odor_strength/data/mayhew_2022/pnas.2116576119.sd03.csv")
    mh = mh.dropna(subset=["SMILES", "transport.ML.odor.probability"]).copy()
    mh = mh.rename(columns={"SMILES": "smiles", "HAC": "hac", "transport.ML.odor.probability": "odor_prob"})
    mh["hac"] = pd.to_numeric(mh["hac"], errors="coerce").fillna(0).astype(np.int16)
    mh["odor_prob"] = pd.to_numeric(mh["odor_prob"], errors="coerce").astype(np.float32)
    mh[["smiles", "hac", "odor_prob"]].to_parquet(OUT_DIR / "mayhew_107k_odorability.parquet", index=False, compression="zstd")
    print(f"  [8/9] mayhew_107k_odorability.parquet: {len(mh):,} molecules", flush=True)

    # 9. Mainland et al. 2015 Human OR Dose-Response Curves (623 DR curves -> fitted pEC50 + Emax across 378/407 human ORs!)
    ml_dir = DATA_SRC / "receptors/mainland_2015_human_OR_screen"
    md = pd.read_csv(ml_dir / "DR.tsv", sep="\t")
    mr = pd.read_csv(ml_dir / "Receptors.tsv", sep="\t")
    mo = pd.read_csv(ml_dir / "Odors.tsv", sep="\t")
    gene_to_seq = dict(zip(rec_out["gene"].astype(str), rec_out["sequence"].astype(str)))

    mr["base_gene"] = mr["Gene"].astype(str).str.split().str[0]
    mr["mut_tok"] = mr["Gene"].astype(str).apply(lambda s: "_".join(s.split()[1:]) if len(s.split()) > 1 else "")
    or_to_info = {}
    for _, r in mr.iterrows():
        bg = str(r["base_gene"])
        if bg in gene_to_seq:
            seq = list(gene_to_seq[bg])
            mut = str(r["mut_tok"])
            if mut:
                for tok in mut.split("_"):
                    m_rx = re.match(r"^([A-Za-z])(\d+)([A-Za-z])$", tok)
                    if m_rx:
                        pos, new_aa = int(m_rx.group(2)) - 1, m_rx.group(3).upper()
                        if 0 <= pos < len(seq):
                            seq[pos] = new_aa
            or_to_info[int(r["OR"])] = (bg, mut, "".join(seq))

    odor_to_smi = {}
    odor_to_ik = {}
    for _, r in mo.dropna(subset=["SMILES"]).iterrows():
        m = Chem.MolFromSmiles(str(r["SMILES"]))
        if m is not None:
            csmi = Chem.MolToSmiles(m, canonical=True)
            odor_to_smi[int(r["Odor"])] = csmi
            try:
                odor_to_ik[int(r["Odor"])] = inchi.MolToInchiKey(m)[:14]
            except Exception:
                odor_to_ik[int(r["Odor"])] = ""

    # Deduplicate against existing M2OR (atlas_gene, ik14, mutation) so zero leak/duplication!
    m2_keys = set(zip(m2_out["atlas_gene"].fillna(""), m2_out["ik14"].fillna(""), m2_out["mutation"].fillna("")))
    ml_rows = []
    for (or_id, od_id), grp in md.groupby(["OR", "Odor"]):
        if int(or_id) not in or_to_info or int(od_id) not in odor_to_smi:
            continue
        bg, mut, seq = or_to_info[int(or_id)]
        smi = odor_to_smi[int(od_id)]
        ik14 = odor_to_ik[int(od_id)]
        if (bg, ik14, mut) in m2_keys:
            continue
        g_s = grp.dropna(subset=["concentration", "NormalizedLuc"]).sort_values("concentration")
        if len(g_s) < 3:
            continue
        concs = g_s["concentration"].values.astype(float)
        lucs = g_s["NormalizedLuc"].values.astype(float)
        base_v = float(np.median(lucs[:2]))
        max_v = float(np.max(lucs))
        span = max_v - base_v
        resp = 1 if (span >= 0.25 and max_v >= 0.35) else 0
        pec50 = float("nan")
        if resp == 1:
            half_v = base_v + 0.5 * span
            above = concs[lucs >= half_v]
            if len(above) and above[0] > 0:
                pec50 = float(np.clip(-math.log10(above[0]), 2.0, 12.0))
        ml_rows.append({
            "atlas_gene": bg, "mutation": mut if mut else None, "is_mutant": int(bool(mut)),
            "sequence": seq, "smiles": smi, "ik14": ik14,
            "emax": round(max_v, 3), "pec50": pec50, "responsive": resp,
        })
    ml_df = pd.DataFrame(ml_rows)
    ml_df.to_parquet(OUT_DIR / "mainland_2015_dr_extra.parquet", index=False, compression="zstd")
    print(f"  [9/11] mainland_2015_dr_extra.parquet: {len(ml_df)} non-overlapping human DR curves (pos={int(ml_df['responsive'].sum()) if len(ml_df) else 0})", flush=True)

    # 10. Keller 2016 Human Perceptual Intensity & Pleasantness (478/478 odorants!)
    kel = pd.read_csv(DATA_SRC / "thresholds_physchem/fichtelmann_2026_odor_strength/data/keller_2016/cleaned_keller_2016.csv", low_memory=False)
    pmol = pd.read_csv(DATA_SRC / "molecules_perception/pyrfume-data/keller_2016/molecules.csv")
    pmol["CID"] = pd.to_numeric(pmol["CID"], errors="coerce")
    pmol = pmol.dropna(subset=["CID"])
    smi_pref = pmol["IsomericSMILES"].fillna(pmol["CanonicalSMILES"]) if "IsomericSMILES" in pmol.columns else pmol["CanonicalSMILES"]
    cid_to_smi = dict(zip(pmol["CID"].astype(int), smi_pref.astype(str)))
    kel["CID_num"] = pd.to_numeric(kel["CID"], errors="coerce")
    kel = kel.dropna(subset=["CID_num"]).copy()
    kel["CID"] = kel["CID_num"].astype(int)
    kel_agg = kel.groupby("CID", as_index=False).agg(
        intensity_mean=("HOW STRONG IS THE SMELL?", "mean"),
        pleasantness_mean=("HOW PLEASANT IS THE SMELL?", "mean"),
        n_ratings=("HOW STRONG IS THE SMELL?", "count"),
        fallback_smi=("raw_pubchem_smiles", "first"),
    )
    kel_agg["smiles"] = kel_agg["CID"].map(cid_to_smi).fillna(kel_agg["fallback_smi"])
    kel_agg = kel_agg.dropna(subset=["smiles", "intensity_mean"]).copy()
    kel_agg = kel_agg[kel_agg["smiles"].astype(str).str.len() > 0].copy()
    kel_agg["intensity_norm"] = (kel_agg["intensity_mean"] / 100.0).clip(0.0, 1.0).astype(np.float32)
    kel_agg["pleasantness_norm"] = (kel_agg["pleasantness_mean"] / 100.0).clip(0.0, 1.0).astype(np.float32)
    kel_agg[["CID", "smiles", "intensity_norm", "pleasantness_norm", "n_ratings"]].to_parquet(
        OUT_DIR / "keller_2016_intensity_480.parquet", index=False, compression="zstd"
    )
    print(f"  [10/11] keller_2016_intensity_480.parquet: {len(kel_agg)} odorants with human perceived intensity & pleasantness", flush=True)

    # 11. 24 Landmark Literature Benchmarks + V3 Baseline Reference Metrics
    lit = pd.read_csv(V3_DIR / "literature_24_benchmarks_audit.csv")
    lit.to_csv(OUT_DIR / "lit_24_benchmarks.csv", index=False)
    v3_aud = json.loads((V3_DIR / "v3_verification_and_odt_audit.json").read_text(encoding="utf-8"))
    (OUT_DIR / "v3_baseline_metrics.json").write_text(json.dumps(v3_aud, indent=2), encoding="utf-8")
    print(f"  [11/11] lit_24_benchmarks.csv ({len(lit)} benchmarks) + v3_baseline_metrics.json", flush=True)

    # Print total compact bundle size
    tot_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*")) / 1e6
    print(f"\nDONE in {time.time()-t0:.1f}s! Total self-contained data_bundle size = {tot_mb:.2f} MB", flush=True)
    for p in sorted(OUT_DIR.glob("*")):
        print(f"  {p.stat().st_size/1e6:6.2f} MB  {p.name}")


if __name__ == "__main__":
    main()
