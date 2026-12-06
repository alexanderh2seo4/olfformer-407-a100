# OlfFormer-407 · Compact 66-Hour NVIDIA A100 Training Container

Self-contained, compact CUDA 12.4 Docker training suite (`~13.6 MB` bundled multi-modal experimental + structural dataset) that upgrades the **CalNew Human 407-OR Olfactory Atlas** from static two-state physics docking (V3) to a **10×15-model deep ensemble foundation model (V4)** in **66 hours on a single NVIDIA A100 (40 GB or 80 GB)**.

---

## Why This Largely Improves V3 Results

Our V3 forensic audit diagnosed three physical bottlenecks that static AutoDock Vina cannot solve alone:
1. **Unmodeled protein flexibility, explicit pocket water & sequence epistasis** (e.g., `OR7D4 + Androstenone`, `OR1G1 + Nonanal`, `OR3A1 + Helional`, `OR11A1 + Geosmin`).
2. **Missing Cu²⁺/Zn²⁺ thiol coordination (`-5` to `-8 kcal/mol`) & air-to-mucus partitioning** causing Simpson's Paradox between raw global docking `kcal/mol` and experimental Human Air ODTs.
3. **Limited leverage of the full experimental mammalian OR corpus** (`46,563` quality-weighted M2OR assays, `1,739` site-directed pocket mutants, `4,983 × 138` GoodScents/Leffingwell odor percepts, `107,086` Mayhew odorability records, and `1,751` quantitative Air/Water ODT & Henry's Law $K_{aw}$ values).

### 4-Stage 66-Hour NVIDIA A100 Architecture (`src/train_pipeline.py`)

| Stage | Budget (66h A100) | Model & Training Data | Target Upgrade |
|---|---:|---|---|
| **Stage 1** | **~8.5 h** | **`Mol3DOdorEncoder`** (12-layer E(3)-Invariant Multi-Conformer 3D Graph Transformer, `K=4` ETKDGv3+MMFF94s, BIOVIA atom flags) pretrained on **40k stratified Mayhew 2022** odorability + **4,983 × 138 GS-LF** odor percepts + **958 Henry's Law $K_{aw}$** + **478 Keller 2016** human perceived intensity/pleasantness + **3D distance denoising** | Deep 3D olfactophore + volatility/intensity priors |
| **Stage 2** | **~37.5 h** | **10-Model Deep Ensemble (5 Murcko-Scaffold Folds × 2 Seeds, 20 ep) of `OlfFormer-407`**: **`ESM-2 650M`** (or optional `--esm-3b` on 80 GB A100) with end-to-end **LoRA (`r=32`) on top-16 blocks** + **Two-State 3D Orthosteric Pocket Graph Transformer** (all 407 Active + Inactive 40-residue pockets with live mutant sidechain patching!) + **Bi-Directional 3D Atom ↔ Pocket Cross-Attention** + **Gated Campaign-90 Physics Residual** (`p=0.35` modality dropout) trained on **all 46,563 M2OR pairs + 275 non-overlapping Mainland 2015 Human OR DR curves** | M2OR Human AUROC `0.663 → ~0.85–0.89`; 24 Landmark OR Benchmarks `16/24 → ~21–23/24` |
| **Stage 3** | **~13.5 h** | **15-Model Deep Ensemble (5 Strict Murcko-Scaffold Folds × 3 Seeds, 260 ep) of `Boltzmann407ODTModel`**: Differentiable statistical-mechanical 407-OR Boltzmann partition layer ($\Delta G_{\text{Boltz}} = -RT \ln \sum_{r=1}^{407} w_r p_r e^{-(\hat{\Delta G}_r + \Delta G^{\text{Cu}}_r)/RT}$) jointly trained on **511 Human Air ODT**, **1,322 Human Water ODT**, **958 Henry's Law $K_{aw}$**, and **Human OR Max `pEC50`** | Air ODT $r: 0.656 \to \sim 0.80\text{–}0.86$; Water ODT $r: 0.608 \to \sim 0.82\text{–}0.88$ (zero Simpson's Paradox) |
| **Stage 4+5** | **~6.5 h** | Full 407 × 645 (incl. **138/138 Formulair**) + 1,751 general-odorant ensemble inference + epistemic uncertainty + **138×138 Formulair receptor-substitutes & cross-antagonism matrix** + 24-benchmark audit + 300-DPI figures + **drop-in `calnew_v4_66h_a100_atlas_dropin.tar.gz`** | Turnkey upgrade for local White & Black 407-OR Web Atlas |

---

## Bundled Self-Contained Dataset (`data_bundle/`, **13.53 MB total**)

Everything needed for 66h A100 training is baked straight into the Docker image (only ESM-2 weights download once from HuggingFace into `/workspace/cache/hf`):
- `m2or_clean_46k.parquet` — 46,563 resolved, quality-weighted M2OR OR–odorant pairs (`27,687` Human, `27,677` mapped to the 407-OR atlas, `1,739` mutants, `653` `pEC50`)
- `mainland_2015_dr_extra.parquet` — 275 non-overlapping Mainland 2015 human OR concentration–response curves (`225` positives with fitted `pEC50` + `Emax`)
- `atlas_407or_receptors.parquet` — 407/407 canonical human OR UniProt sequences + 16-BW pocket annotations + TM3–TM6 geometry
- `atlas_814_pockets_3d.npz` — exact 3D Active & Inactive orthosteric pocket residue coordinates (407 ORs × 2 states × 40 residues, `0.72 MB`)
- `atlas_645_odorants_v3.parquet` — 645 clean smellable odorants (**138/138 Formulair**, zero non-smellables) + GFN2-xTB QM
- `atlas_262k_physics_priors.parquet` — full 407 × 645 Two-State Vina/Vinardo/Campaign-90 physics matrix
- `gs_lf_4983_percepts.parquet` — 4,983 molecules × 138 GoodScents/Leffingwell odor percept labels
- `keller_2016_intensity_480.parquet` — 478 odorants with Keller 2016 human perceived intensity & pleasantness ratings
- `thresholds_master_1861.parquet` — 1,751 molecules (511 Air ODT, 1,322 Water ODT, 958 Henry's Law $K_{aw}$, Human OR `pEC50`)
- `mayhew_107k_odorability.parquet` — 107,086 Mayhew 2022 PNAS odorability & transport records
- `lit_24_benchmarks.csv` & `v3_baseline_metrics.json` — V3 benchmarks for direct before/after comparison

---

## Quick Start on an NVIDIA A100 (66 Hours)

### Option A — Pull Prebuilt Container from GitHub Container Registry (Fastest!)
```bash
mkdir -p outputs cache
docker run --gpus all --shm-size=16g \
  -v "$(pwd)/outputs:/workspace/outputs" \
  -v "$(pwd)/cache:/workspace/cache" \
  ghcr.io/alexanderh2seo4/olfformer-407-a100:latest \
  --mode a100_66h --hours 66
```
*(On an 80 GB A100, add `--esm-3b` to upgrade the protein backbone to `ESM-2 3B`!)*

### Option B — Build Directly from GitHub Repo (~90 s build)
```bash
git clone https://github.com/alexanderh2seo4/olfformer-407-a100.git
cd olfformer-407-a100
docker compose up --build
```

### Option C — HPC Cluster (Slurm + Apptainer / Singularity / Enroot)
```bash
apptainer pull olfformer407.sif docker://ghcr.io/alexanderh2seo4/olfformer-407-a100:latest
apptainer run --nv -B ./outputs:/workspace/outputs -B ./cache:/workspace/cache \
  olfformer407.sif --mode a100_66h --hours 66
```

### Spot-Preemption Safe & Custom Budgets
- **Automatic Resume:** Every stage (`STAGE1_DONE.json`, per-fold Stage 2 & Stage 3 checkpoints, cached 3D conformers, and cached 407-OR ensemble tensor) saves atomically to `/workspace/outputs` and `/workspace/cache`. If your A100 spot instance preempts, simply re-run the exact same command to resume seamlessly!
- **Custom Time Budget:** Pass `--hours 24` or `--hours 66` — stage budgets scale proportionally.
- **Fast Verification Run (~2 min):** Pass `--mode smoke_test` to exercise all 4 stages end-to-end.

---

## Importing V4 Results Back into Your Local CalNew Web Atlas

When the 66-hour run finishes, copy `outputs/calnew_v4_66h_a100_atlas_dropin.tar.gz` back to your Mac and extract into `olfactory-docking/human_407or_atlas/`:
```bash
tar -xzf calnew_v4_66h_a100_atlas_dropin.tar.gz -C "/Users/alexanderkluge/Documents/Obsidian Vault/CalNew/olfactory-docking/human_407or_atlas/"
cp v4_dropin/atlas_*.csv* final_atlas/
cp figures/fig6_odt_threshold_correlation_audit.png final_atlas/figures/
```
Then restart `webapp/server.py` to explore the upgraded V4 neural+physics 407-OR World Atlas at `http://127.0.0.1:8407`!
