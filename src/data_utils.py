"""3D Molecular Graph Featurizer (Multi-Conformer RBF + BIOVIA Pharmacophore Atom Flags),
Two-State 3D Orthosteric Pocket Loader (with Mutant Sidechain Patching), and Strict Murcko Scaffold Splits.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import AllChem, ChemicalFeatures, Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B"]
HYB_TYPES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPE_MAP = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
}
AA1_TO_IDX = {
    "A": 0, "C": 1, "D": 2, "E": 3, "F": 4, "G": 5, "H": 6, "I": 7,
    "K": 8, "L": 9, "M": 10, "N": 11, "P": 12, "Q": 13, "R": 14,
    "S": 15, "T": 16, "V": 17, "W": 18, "Y": 19,
}

# Precompiled SMARTS for global physicochemical & functional chemistry descriptors
SMARTS_PATTERNS = [
    Chem.MolFromSmarts("[#16X2H1]"),                            # free thiol (-SH)
    Chem.MolFromSmarts("[#16]"),                               # any sulfur
    Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),               # carboxylic acid
    Chem.MolFromSmarts("[NX3,NX4+;!$(NC=O);!$([n])]"),         # aliphatic amine
    Chem.MolFromSmarts("[CX3H1](=O)[#6]"),                     # aldehyde
    Chem.MolFromSmarts("[#6][CX3](=O)[#6]"),                   # ketone
    Chem.MolFromSmarts("[#6][CX3](=O)O[#6]"),                  # ester / lactone
    Chem.MolFromSmarts("c1cnccn1"),                            # pyrazine
    Chem.MolFromSmarts("[CX2]#N"),                             # nitrile
    Chem.MolFromSmarts("[OX2H1]"),                             # hydroxyl (-OH)
    Chem.MolFromSmarts("[r12,r13,r14,r15,r16,r17,r18]"),       # macrocycle (musk!)
]

ATOM_FEAT_DIM = 36
GLOBAL_FEAT_DIM = 24

_FDEF = None


def _get_fdef():
    global _FDEF
    if _FDEF is None:
        _FDEF = ChemicalFeatures.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))
    return _FDEF


def canonical_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return ""
    return Chem.MolToSmiles(m, canonical=True)


def murcko_scaffold_key(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return str(smi)
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        if sc:
            return sc
    except Exception:
        pass
    return Chem.MolToSmiles(m, canonical=True)


def make_scaffold_folds(smiles_list: Sequence[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Strict Bemis-Murcko scaffold k-fold assignment (deterministic & balanced across folds)."""
    scaf_groups: Dict[str, List[int]] = {}
    for idx, smi in enumerate(smiles_list):
        key = murcko_scaffold_key(smi)
        scaf_groups.setdefault(key, []).append(idx)

    # Sort groups largest-first (with deterministic tiebreak) and greedily assign to least-full fold
    rng = np.random.default_rng(seed)
    items = list(scaf_groups.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))

    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    folds = np.zeros(len(smiles_list), dtype=np.int64)
    for _, idxs in items:
        f = int(np.argmin(fold_sizes))
        folds[idxs] = f
        fold_sizes[f] += len(idxs)
    return folds


def _featurize_one_smiles(args: Tuple[str, int, int]) -> Tuple[str, Optional[Dict[str, np.ndarray]]]:
    smi, k_confs, max_atoms = args
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return smi, None

    # Keep largest organic fragment if salt/counterion present
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda f: f.GetNumHeavyAtoms())

    n_heavy = mol.GetNumAtoms()
    if n_heavy > max_atoms:
        # Truncate descriptors safely without crashing (rare >48 heavy atom outliers)
        return smi, None

    # 3D Multi-conformer ETKDGv3 embedding + MMFF94s minimization
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, k_confs), params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=1, params=params))
    if not cids:
        AllChem.Compute2DCoords(mol_h)
        cids = [0]
    else:
        for cid in cids:
            try:
                AllChem.MMFFOptimizeMolecule(mol_h, confId=cid, maxIters=120)
            except Exception:
                pass
    mol3d = Chem.RemoveHs(mol_h)
    n_at = mol3d.GetNumAtoms()
    if n_at == 0 or n_at > max_atoms:
        return smi, None

    # Compute mean & std pairwise 3D distance matrix across conformers
    dist_stack = []
    for cid in range(mol3d.GetNumConformers()):
        conf = mol3d.GetConformer(cid)
        xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_at)], dtype=np.float32)
        dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
        dist_stack.append(dmat)
    dist_mean = np.mean(dist_stack, axis=0).astype(np.float16)

    # BIOVIA-mapped pharmacophore atom flags (HBA, HBD, HYD, RA, NI, SUL)
    fdef = _get_fdef()
    pharm_flags = np.zeros((n_at, 6), dtype=np.float32)
    fam_col = {"Acceptor": 0, "Donor": 1, "Hydrophobe": 2, "LumpedHydrophobe": 2, "Aromatic": 3, "NegIonizable": 4}
    try:
        for f in fdef.GetFeaturesForMol(mol3d):
            col = fam_col.get(f.GetFamily())
            if col is not None:
                for aid in f.GetAtomIds():
                    if aid < n_at:
                        pharm_flags[aid, col] = 1.0
    except Exception:
        pass
    for i, a in enumerate(mol3d.GetAtoms()):
        if a.GetSymbol() == "S":
            pharm_flags[i, 5] = 1.0
        elif a.GetSymbol() == "C" and not a.GetIsAromatic() and all(nb.GetSymbol() in ("C", "H") for nb in a.GetNeighbors()):
            pharm_flags[i, 2] = 1.0

    # Partial charges & Crippen atomic logP/MR
    try:
        AllChem.ComputeGasteigerCharges(mol3d)
    except Exception:
        pass
    try:
        crip = Crippen._GetAtomContribs(mol3d)
    except Exception:
        crip = [(0.0, 0.0)] * n_at

    # Build per-atom feature matrix (n_at, 36)
    atom_f = np.zeros((n_at, ATOM_FEAT_DIM), dtype=np.float32)
    ring_info = mol3d.GetRingInfo()
    for i, a in enumerate(mol3d.GetAtoms()):
        sym = a.GetSymbol()
        s_idx = ATOM_SYMBOLS.index(sym) if sym in ATOM_SYMBOLS else len(ATOM_SYMBOLS)
        atom_f[i, s_idx] = 1.0                                      # 0..10 (11)
        atom_f[i, 11] = min(a.GetDegree(), 6) / 6.0
        atom_f[i, 12] = np.clip(a.GetFormalCharge(), -2, 2) / 2.0
        atom_f[i, 13] = min(a.GetTotalNumHs(), 4) / 4.0
        atom_f[i, 14] = 1.0 if a.GetIsAromatic() else 0.0
        atom_f[i, 15] = 1.0 if a.IsInRing() else 0.0
        hyb = a.GetHybridization()
        if hyb in HYB_TYPES:
            atom_f[i, 16 + HYB_TYPES.index(hyb)] = 1.0              # 16..20 (5)
        for rs_i, rs in enumerate((3, 4, 5, 6, 7)):
            if ring_info.IsAtomInRingOfSize(i, rs):
                atom_f[i, 21 + rs_i] = 1.0                          # 21..25 (5)
        # Gasteiger charge & Crippen logP / MR
        try:
            q = float(a.GetProp("_GasteigerCharge"))
            if not math.isfinite(q):
                q = 0.0
        except Exception:
            q = 0.0
        atom_f[i, 26] = float(np.clip(q, -1.5, 1.5))
        atom_f[i, 27] = float(np.clip(crip[i][0], -2.0, 2.0)) / 2.0
        atom_f[i, 28] = float(np.clip(crip[i][1], 0.0, 10.0)) / 10.0
        atom_f[i, 29] = 1.0 if a.HasProp("_CIPCode") else 0.0
        atom_f[i, 30:36] = pharm_flags[i]                           # 30..35 (6 BIOVIA flags)

    # Bond-type adjacency matrix (n_at, n_at)
    bond_mat = np.zeros((n_at, n_at), dtype=np.uint8)
    for b in mol3d.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = BOND_TYPE_MAP.get(b.GetBondType(), 1)
        if b.GetIsConjugated() and bt < 4:
            bt = 5
        bond_mat[u, v] = bt
        bond_mat[v, u] = bt

    # Global 24-dim physicochemical + functional chemistry vector
    mw = float(Descriptors.MolWt(mol3d))
    logp = float(Crippen.MolLogP(mol3d))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol3d))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol3d))
    n_hbd = float(rdMolDescriptors.CalcNumHBD(mol3d))
    n_hba = float(rdMolDescriptors.CalcNumHBA(mol3d))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol3d))
    n_rings = float(rdMolDescriptors.CalcNumRings(mol3d))
    n_arom = float(rdMolDescriptors.CalcNumAromaticRings(mol3d))
    mr = float(Crippen.MolMR(mol3d))
    asa = float(rdMolDescriptors.CalcLabuteASA(mol3d))
    try:
        qed_v = float(QED.qed(mol3d))
    except Exception:
        qed_v = 0.5
    sm_counts = [min(len(mol3d.GetSubstructMatches(p)), 4) / 4.0 if p is not None else 0.0 for p in SMARTS_PATTERNS]

    g_vec = np.array([
        mw / 300.0,
        logp / 5.0,
        tpsa / 100.0,
        n_at / 30.0,
        n_rot / 10.0,
        n_hbd / 4.0,
        n_hba / 6.0,
        fsp3,
        n_rings / 4.0,
        n_arom / 3.0,
        mr / 100.0,
        asa / 150.0,
        qed_v,
        *sm_counts,
    ], dtype=np.float32)  # 13 + 11 = 24 dims!

    return smi, {
        "atom_f": atom_f.astype(np.float16),
        "dist": dist_mean,
        "bond": bond_mat,
        "g_vec": g_vec,
    }


class Mol3DGraphCache:
    """Disk-backed cache of 3D multi-conformer molecular graphs for instant A100 training & resume."""

    def __init__(self, cache_path: Path, k_confs: int = 3, max_atoms: int = 48):
        self.cache_path = cache_path
        self.k_confs = k_confs
        self.max_atoms = max_atoms
        self.graphs: Dict[str, Dict[str, np.ndarray]] = {}
        if self.cache_path.exists():
            self.graphs = torch.load(self.cache_path, weights_only=False)

    def ensure_smiles(self, smiles_list: Sequence[str], num_workers: int = 4) -> None:
        todo = sorted({str(s) for s in smiles_list if isinstance(s, str) and s and str(s) not in self.graphs})
        if not todo:
            return
        print(f"  [Mol3DGraphCache] Computing 3D conformers (K={self.k_confs}) for {len(todo):,} unique molecules...", flush=True)
        tasks = [(s, self.k_confs, self.max_atoms) for s in todo]
        if num_workers > 1 and len(todo) >= 200:
            with ProcessPoolExecutor(max_workers=num_workers) as ex:
                for smi, g in ex.map(_featurize_one_smiles, tasks, chunksize=32):
                    if g is not None:
                        self.graphs[smi] = g
        else:
            for t in tasks:
                smi, g = _featurize_one_smiles(t)
                if g is not None:
                    self.graphs[smi] = g
        tmp = self.cache_path.with_suffix(".tmp.pt")
        torch.save(self.graphs, tmp)
        os.replace(tmp, self.cache_path)
        print(f"  [Mol3DGraphCache] Saved {len(self.graphs):,} 3D graphs -> {self.cache_path.name}", flush=True)

    def get(self, smi: str) -> Optional[Dict[str, np.ndarray]]:
        return self.graphs.get(str(smi))


def collate_mol_graphs(graphs: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    """Pad a batch of 3D molecular graphs cleanly into dense tensors."""
    bsz = len(graphs)
    max_n = max(g["atom_f"].shape[0] for g in graphs)
    atom_f = torch.zeros((bsz, max_n, ATOM_FEAT_DIM), dtype=torch.float32)
    dist = torch.zeros((bsz, max_n, max_n), dtype=torch.float32)
    bond = torch.zeros((bsz, max_n, max_n), dtype=torch.long)
    mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    g_vec = torch.zeros((bsz, GLOBAL_FEAT_DIM), dtype=torch.float32)

    for i, g in enumerate(graphs):
        n = g["atom_f"].shape[0]
        atom_f[i, :n] = torch.from_numpy(g["atom_f"].astype(np.float32))
        dist[i, :n, :n] = torch.from_numpy(g["dist"].astype(np.float32))
        bond[i, :n, :n] = torch.from_numpy(g["bond"].astype(np.int64))
        mask[i, :n] = True
        g_vec[i] = torch.from_numpy(g["g_vec"].astype(np.float32))
    return {"atom_f": atom_f, "dist": dist, "bond": bond, "mask": mask, "g_vec": g_vec}


class TwoStatePocketStore:
    """In-memory store of all 407 human ORs' Active + Inactive 3D orthosteric pockets
    with live site-directed mutation patching (e.g. M81V, D296N, R88W_T133M)!
    """

    def __init__(self, npz_path: Path):
        z = np.load(npz_path, allow_pickle=True)
        self.genes = [str(g) for g in z["genes"]]
        self.gene_to_idx = {g: i for i, g in enumerate(self.genes)}
        self.act_aa = z["act_aa"].astype(np.int64)
        self.act_bw = z["act_bw"].astype(np.int64)
        self.act_rseq = z["act_rseq"].astype(np.int64)
        self.act_ca = z["act_ca"].astype(np.float32)
        self.act_sc = z["act_sc"].astype(np.float32)
        self.act_mask = z["act_mask"].astype(bool)

        self.in_aa = z["in_aa"].astype(np.int64)
        self.in_bw = z["in_bw"].astype(np.int64)
        self.in_rseq = z["in_rseq"].astype(np.int64)
        self.in_ca = z["in_ca"].astype(np.float32)
        self.in_sc = z["in_sc"].astype(np.float32)
        self.in_mask = z["in_mask"].astype(bool)
        self.max_res = self.act_aa.shape[1]

    def get_pocket_tensors(self, atlas_gene: Optional[str], mutation: Optional[str] = None) -> Dict[str, np.ndarray]:
        if not atlas_gene or str(atlas_gene) not in self.gene_to_idx:
            return {
                "has_3d": np.array(0.0, dtype=np.float32),
                "act_aa": np.full(self.max_res, 20, dtype=np.int64),
                "act_bw": np.zeros(self.max_res, dtype=np.int64),
                "act_sc": np.zeros((self.max_res, 3), dtype=np.float32),
                "act_disp": np.zeros(self.max_res, dtype=np.float32),
                "act_mask": np.zeros(self.max_res, dtype=bool),
            }
        idx = self.gene_to_idx[str(atlas_gene)]
        aa = self.act_aa[idx].copy()
        rseq = self.act_rseq[idx]
        # Apply point mutations directly onto the 3D pocket residue identities!
        if isinstance(mutation, str) and mutation and mutation.lower() != "nan":
            for tok in re.split(r"[_/,;\s]+", mutation.strip()):
                m = re.match(r"^[A-Za-z](\d+)([A-Za-z])$", tok)
                if m:
                    pos, mut_aa = int(m.group(1)), m.group(2).upper()
                    if mut_aa in AA1_TO_IDX:
                        aa[rseq == pos] = AA1_TO_IDX[mut_aa]

        # Compute Active-vs-Inactive sidechain displacement per residue (matched by resnum)
        in_map = {int(r): self.in_sc[idx, j] for j, r in enumerate(self.in_rseq[idx]) if self.in_mask[idx, j]}
        disp = np.zeros(self.max_res, dtype=np.float32)
        for j in range(self.max_res):
            if self.act_mask[idx, j]:
                rn = int(rseq[j])
                if rn in in_map:
                    disp[j] = float(np.linalg.norm(self.act_sc[idx, j] - in_map[rn]))
        return {
            "has_3d": np.array(1.0, dtype=np.float32),
            "act_aa": aa,
            "act_bw": self.act_bw[idx],
            "act_sc": self.act_sc[idx],
            "act_disp": disp,
            "act_mask": self.act_mask[idx],
        }


def collate_pockets(p_list: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    return {
        "has_3d": torch.tensor(np.stack([p["has_3d"] for p in p_list]), dtype=torch.float32),
        "act_aa": torch.tensor(np.stack([p["act_aa"] for p in p_list]), dtype=torch.long),
        "act_bw": torch.tensor(np.stack([p["act_bw"] for p in p_list]), dtype=torch.long),
        "act_sc": torch.tensor(np.stack([p["act_sc"] for p in p_list]), dtype=torch.float32),
        "act_disp": torch.tensor(np.stack([p["act_disp"] for p in p_list]), dtype=torch.float32),
        "act_mask": torch.tensor(np.stack([p["act_mask"] for p in p_list]), dtype=torch.bool),
    }
