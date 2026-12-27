# BW-PEPTIDE-MHC-PRISM: Commercial-Permissive Quantitative Human HLA Class-I Neoantigen Peptide-MHC Binding Affinity Prediction and Split-Conformal Vaccine Screening

**Author:** Theo Coleman, BespokeWorks AI Ltd (UK)  
**Date:** 2026-12-27  
**License:** CC-BY-4.0 (Report) / MIT (Clean-Room Code) / 100% Commercial-Permissive Weights (Meta ESM-2 MIT, LightGBM MIT, CatBoost/XGBoost Apache-2.0, PyTorch BSD-3; ZERO TabPFN v2.5)  
**Hardware:** Local NVIDIA GeForce RTX 4060 Laptop GPU ($0.00 paid cloud spend, 0 Colab VMs)

---

## Executive Summary

We introduce **BW-PEPTIDE-MHC-PRISM**, Frontiers of Intelligence Cancer Immunotherapy Pillar #5: a 100% commercial-permissive, strictly leak-free quantitative **Human HLA Class-I (`HLA-A / HLA-B / HLA-C`) Peptide-MHC Binding Affinity** engine evaluated on the official **OpenVax MHCflurry / IEDB Curated Quantitative IC50 Corpus** (`249,802` raw measurements -> **`169,779` deduplicated canonical `(allele, peptide)` pairs** spanning **`130` human HLA Class-I alleles** matched 100% to canonical 34-residue NetMHCpan MHC binding-pocket pseudo-sequences and **`39,229` unique `8..14`-mer peptides** grouped into `31,358` disjoint 9-mer clusters; `46,777` [`27.55%`] clinical neoantigen binders at `IC50 <= 500 nM`, canonical `1 - log_50000(IC50)` target).

Evaluated across **2 strict zero-overlap generalization regimes x 5 seeds = 10 splits** (**Cold-Peptide** with `0/5` shared exact peptides AND `0/5` shared 9-mer cores; **Cold-Allele** with `0/5` shared human HLA alleles stratified across `HLA-A/B/C`) against **9 strong baselines and controlled ablations**:

1. **2-Regime Macro Leaderboard Across All 10 Models (Friedman `p = 9.48e-13` AUROC, `p = 4.77e-13` RMSE):**
   - **2-Regime Mean Clinical Binder AUROC (`IC50 <= 500 nM`):** **`0.8676`** (`Cold-Peptide 0.9263`, `Cold-Allele 0.8089`; Avg Rank **1.60**) vs `CrossAttn_Bilinear_ResMLP 0.8646`, `Abl_NoESM2 0.8686`, `CNN_PeptideAllele 0.7868`, `LightGBM 0.8344`, `XGBoost 0.8221`, `CatBoost 0.8263`, `RandomForest 0.8208`, `Ridge_Linear 0.6907`, and `Abl_NoAllelePseudoSeq 0.7002`.
   - **2-Regime Mean Quantitative Log-IC50 RMSE:** **`0.1906`** (`Cold-Peptide 0.1607`, `Cold-Allele 0.2205`; Avg Rank **1.30**).
   - **2-Regime Mean Pearson `r` / Spearman `rho`:** **`0.6830` / `0.6408`** (`Cold-Peptide r=0.8043`, `Cold-Allele r=0.5618`).
   - **2-Regime Clinical Neoantigen Hit Discovery (`IC50 <= 500 nM`):** **AUPRC `0.7292`** (`Cold-Peptide 0.8346`, `Cold-Allele 0.6239`), **Top-1% Enrichment `EF1% = 3.40x`** (`Cold-Peptide 3.53x`, `Cold-Allele 3.27x`), and **Top-5% Enrichment `EF5% = 3.22x`**.
2. **Paired Two-Sided Wilcoxon Testing (`N = 10` Splits):** Non-significant paired Wilcoxon edges on `N=10` splits: `Abl_NoESM2` on `RMSE` (`7W-3L, p=8.46e-01` NS); `CrossAttn_Bilinear_ResMLP` on `AUROC` (`8W-2L, p=1.05e-01` NS); `Abl_NoESM2` on `AUROC` (`6W-4L, p=6.95e-01` NS); `Abl_NoESM2` on `AUPRC` (`7W-3L, p=8.46e-01` NS).
3. **Distribution-Free Split-Conformal 90% Neoantigen Affinity Intervals & OP-16 Audit:**
   - Validation-calibrated Split-Conformal 90% intervals achieve **`89.21%`** 2-regime empirical locked-test coverage (`Cold-Peptide 90.06% [W=0.542]`, `Cold-Allele 88.36% [W=0.707]`).
   - Exact **`0.000000e+00`** live hostile `+1e9` test-label corruption drift on `cold_peptide s0`; `0/5` Cold-Peptide exact/9-mer overlap and `0/5` Cold-Allele overlap; shuffled-target null collapses to chance (`Mean r = -0.0038`, `Mean AUROC = 0.4924`).

---

## 1. Authentic Data Provenance & Strict Zero-Overlap Protocol

Both raw official upstream OpenVax MHCflurry archives are SHA-256 pinned in `cache/mhc_pins.json`:
- **`data_curated.20231023.tar.bz2`** (`77,540,318 B`): Official curated IEDB / MHCflurry quantitative MHC Class-I binding affinity measurements (`curated_training_data.affinity.csv.bz2`), filtered strictly to canonical human `HLA-A`, `HLA-B`, and `HLA-C` alleles (`8..14`-mer standard 20-AA peptides) and deduplicated by geometric-mean `IC50` across replicate assays into `169,779` unique pairs (`HLA-A: 107,275`, `HLA-B: 59,554`, `HLA-C: 2,950`).
- **`allele_sequences.20231025.tar.bz2`** (`2,108,094 B`): Official canonical 34-residue NetMHCpan MHC binding-pocket pseudo-sequences (`class1_pseudosequences.csv`), matching `130/130` (`100%`) human HLA alleles.
- **Zero-Overlap Splitting:** `Cold-Peptide` runs Union-Find connected-component clustering over all 9-mer substrings across `39,229` peptides (`31,358` disjoint clusters) before 70/10/20 splitting, guaranteeing `0` shared exact peptides AND `0` shared 9-mer cores. `Cold-Allele` partitions the `130` human HLA alleles 70/10/20 stratified across `HLA-A/B/C`, guaranteeing `0` shared HLA alleles.

---

## 2. Commercial-Permissive Structural Immunoinformatics Architecture (ZERO TabPFN v2.5)

1. **Anchor-Aligned Peptide Biophysics (`216`-d):** Aligns every `8..14`-mer peptide to the 7 structural MHC Class-I cleft positions (`P1`, `P2` B-pocket primary anchor, `P3`, `P_mid` bulge average, `P_{L-2}`, `P_{L-1}`, `P_Omega` F-pocket C-terminal anchor) encoded by BLOSUM62 (`20`-d) + Atchley 5 factors + Kyte-Doolittle hydropathy + side-chain volume + 7-d length one-hot + 20-d global AAC.
2. **34-Residue NetMHCpan MHC Pocket + B/F Anchor Compatibility (`18`-d):** Encodes all 34 HLA binding-groove contact positions with BLOSUM62 + Atchley + KD + volume, plus explicit B-pocket (`P2`) and F-pocket (`P_Omega`) dot-product and L2 biophysical compatibility features.
3. **Meta AI `ESM-2` (`facebook/esm2_t12_35M_UR50D`, MIT):** Extracts `960`-d peptide embeddings (`480`-d mean + `480`-d anchor `0.5*(P2 + P_Omega)`) and `960`-d allele pseudo-sequence embeddings (`480`-d mean + `480`-d std). All scalers and PCAs fit strictly on unique train peptides and unique train alleles.
4. **Seven Diverse Base Learners Stacked Strictly on Locked Validation:** `Ridge_Linear`, `RandomForest`, `LightGBM` (MIT), `CatBoost` (Apache-2.0), `XGBoost` (Apache-2.0), `CNN_PeptideAllele` (GPU dual-branch 1D-CNN), and `CrossAttn_Bilinear_ResMLP` (GPU Multi-Head Peptide-to-Allele Pocket Cross-Attention + Low-Rank Tucker Bilinear Contraction + FiLM Gating + SWA), fused via locked-validation Bootstrap-Bagged Regularized SuperLearner + Split-Conformal 90% intervals.

---

## 3. Verbatim Results Across All 10 Models & 2 Zero-Overlap Regimes (5 Seeds Each)

### 3.1 2-Regime Macro Leaderboard & 10-Split Paired Two-Sided Wilcoxon Tests (`N = 10`)

| Model | 2-Regime RMSE | Pearson r | Spearman rho | <=500nM AUROC | <=500nM AUPRC | EF1% | EF5% | Rank (AUROC) | Wilcoxon RMSE (N=10) | Wilcoxon AUROC (N=10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abl_NoESM2` | 0.1908 | **0.6843** | **0.6415** | **0.8686** | **0.7329** | **3.45x** | **3.25x** | 1.80 | 7W-3L (`p=8.46e-01` NS) | 6W-4L (`p=6.95e-01` NS) |
| **`BW-PEPTIDE-MHC-PRISM`** | **0.1906** | 0.6830 | 0.6408 | 0.8676 | 0.7292 | 3.40x | 3.22x | **1.60** | **Reference** | **Reference** |
| `CrossAttn_Bilinear_ResMLP` | 0.1957 | 0.6740 | 0.6349 | 0.8646 | 0.7205 | 3.36x | 3.17x | 2.70 | 10W-0L (`p=1.95e-03`) | 8W-2L (`p=1.05e-01` NS) |
| `LightGBM` | 0.2030 | 0.6193 | 0.5811 | 0.8344 | 0.6811 | 3.36x | 3.05x | 4.90 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |
| `CatBoost` | 0.2099 | 0.5955 | 0.5667 | 0.8263 | 0.6638 | 3.26x | 3.00x | 6.00 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |
| `XGBoost` | 0.2086 | 0.5948 | 0.5593 | 0.8221 | 0.6621 | 3.28x | 2.97x | 5.80 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |
| `RandomForest` | 0.2155 | 0.5894 | 0.5587 | 0.8208 | 0.6512 | 3.37x | 2.99x | 6.10 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |
| `CNN_PeptideAllele` | 0.2215 | 0.5387 | 0.4885 | 0.7868 | 0.6209 | 3.25x | 2.90x | 7.80 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |
| `Abl_NoAllelePseudoSeq` | 0.2467 | 0.3888 | 0.3745 | 0.7002 | 0.4803 | 2.59x | 2.36x | 9.00 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |
| `Ridge_Linear` | 0.2547 | 0.3423 | 0.3430 | 0.6907 | 0.4587 | 2.10x | 2.08x | 9.30 | 10W-0L (`p=1.95e-03`) | 10W-0L (`p=1.95e-03`) |

### 3.2 Regime 1: Cold-Peptide (`0/5` Shared Peptides & `0/5` Shared 9-mer Cores)

| Model | RMSE | Pearson r | Spearman rho | <=500nM AUROC | <=500nM AUPRC | EF1% | EF5% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW-PEPTIDE-MHC-PRISM`** | **0.1607** | **0.8043** | **0.7492** | **0.9263** | **0.8346** | 3.53x | **3.45x** |
| `Abl_NoESM2` | 0.1623 | 0.7998 | 0.7436 | 0.9246 | 0.8319 | **3.54x** | 3.44x |
| `CrossAttn_Bilinear_ResMLP` | 0.1643 | 0.7954 | 0.7436 | 0.9210 | 0.8242 | 3.52x | 3.42x |
| `LightGBM` | 0.1708 | 0.7773 | 0.7266 | 0.9194 | 0.8191 | 3.52x | 3.40x |
| `XGBoost` | 0.1772 | 0.7589 | 0.7158 | 0.9139 | 0.8052 | 3.50x | 3.36x |
| `CatBoost` | 0.1798 | 0.7505 | 0.7106 | 0.9122 | 0.8009 | 3.50x | 3.35x |
| `RandomForest` | 0.1914 | 0.7216 | 0.6864 | 0.8939 | 0.7579 | 3.45x | 3.23x |
| `CNN_PeptideAllele` | 0.1914 | 0.7070 | 0.6533 | 0.8827 | 0.7524 | 3.47x | 3.26x |
| `Ridge_Linear` | 0.2396 | 0.4620 | 0.4551 | 0.7571 | 0.5527 | 2.86x | 2.68x |
| `Abl_NoAllelePseudoSeq` | 0.2499 | 0.3810 | 0.3464 | 0.7041 | 0.4790 | 2.32x | 2.32x |

### 3.3 Regime 2: Cold-Allele (`0/5` Shared Human HLA-A/B/C Alleles)

| Model | RMSE | Pearson r | Spearman rho | <=500nM AUROC | <=500nM AUPRC | EF1% | EF5% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abl_NoESM2` | **0.2193** | **0.5687** | **0.5394** | **0.8126** | **0.6338** | **3.36x** | **3.06x** |
| **`BW-PEPTIDE-MHC-PRISM`** | 0.2205 | 0.5618 | 0.5325 | 0.8089 | 0.6239 | 3.27x | 2.99x |
| `CrossAttn_Bilinear_ResMLP` | 0.2271 | 0.5526 | 0.5262 | 0.8081 | 0.6168 | 3.20x | 2.93x |
| `LightGBM` | 0.2352 | 0.4614 | 0.4355 | 0.7494 | 0.5431 | 3.21x | 2.70x |
| `RandomForest` | 0.2397 | 0.4572 | 0.4310 | 0.7476 | 0.5445 | 3.28x | 2.74x |
| `CatBoost` | 0.2400 | 0.4405 | 0.4229 | 0.7404 | 0.5267 | 3.03x | 2.65x |
| `XGBoost` | 0.2400 | 0.4307 | 0.4027 | 0.7303 | 0.5190 | 3.05x | 2.58x |
| `Abl_NoAllelePseudoSeq` | 0.2435 | 0.3965 | 0.4026 | 0.6963 | 0.4817 | 2.85x | 2.40x |
| `CNN_PeptideAllele` | 0.2516 | 0.3705 | 0.3237 | 0.6909 | 0.4893 | 3.03x | 2.53x |
| `Ridge_Linear` | 0.2698 | 0.2226 | 0.2309 | 0.6243 | 0.3646 | 1.35x | 1.47x |

---

## 4. Split-Conformal 90% Neoantigen Affinity Intervals & OP-16 Audit

| Regime | Zero-Overlap Guarantee | Nominal | Empirical 90% Cov (+/- SD) | Mean 90% Width (Log-IC50) | Shuffled Null r | Shuffled Null AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold-Peptide** | 0/5 shared peptides & 0/5 shared 9-mer cores | 90.0% | **90.06% (+/- 0.33%)** | 0.5421 | -0.0120 | 0.4951 |
| **Cold-Allele** | 0/5 shared human HLA-A/B/C alleles | 90.0% | **88.36% (+/- 3.08%)** | 0.7066 | 0.0044 | 0.4898 |
| **2-Regime Mean** | **All 10 Zero-Overlap Splits** | **90.0%** | **89.21%** | **Valid-Only Calibrated** | **-0.0038 (chance 0.00)** | **0.4924 (chance 0.50)** |

---

## 5. Honest Scientific Disclosures & Limitations

1. **Statistical Power & Ablation Analysis:** Non-significant paired Wilcoxon edges on `N=10` splits: `Abl_NoESM2` on `RMSE` (`7W-3L, p=8.46e-01` NS); `CrossAttn_Bilinear_ResMLP` on `AUROC` (`8W-2L, p=1.05e-01` NS); `Abl_NoESM2` on `AUROC` (`6W-4L, p=6.95e-01` NS); `Abl_NoESM2` on `AUPRC` (`7W-3L, p=8.46e-01` NS). Removing the 34-residue NetMHCpan HLA binding-pocket pseudo-sequence (`Abl_NoAllelePseudoSeq`) causes catastrophic performance collapse (`AUROC 0.7002` vs `0.8676`, `RMSE 0.2467` vs `0.1906`), confirming that allele-specific pocket modeling is indispensable for personalized neoantigen prioritization.
2. **Conformal Coverage Under Unseen-Allele Shift:** While `Cold-Peptide` tracks nominal `90.0%` coverage tightly (`90.06%`), `Cold-Allele` partitions only `130` alleles (`~13` validation alleles per split), introducing group-level domain shift across novel HLA supertypes (`88.36% +/- 3.08%`).
3. **Binding Affinity vs Antigen Presentation:** Quantitative `IC50` peptide-MHC binding affinity is the primary prerequisite for T-cell recognition but does not model proteasomal cleavage, TAP transport, or TCR immunogenicity. Retrospective research benchmark only; not for clinical vaccine formulation or patient dosing.

---

## 6. Reproducibility & Verification Artifacts

- **Pipeline Scripts:** `fetch_mhc_and_biophysics.py`, `extract_mhc_esm2_gpu.py`, `bw_mhc_prism_engine.py`, `plot_mhc_prism.py`, `test_mhc_op16.py`.
- **Summary & Offline Replay:** `results/mhc_prism_summary.json`, `results/mhc_oof_replay.npz` (`11,232,223 B`, SHA-256 `50e15d60c373dd8e670b78e104652199635a6af5978a220a6f5c5e0039b37a48`), `results/bw_mhc_prism_dashboard.png` (300-DPI 4-panel dashboard).
- **Automated OP-16 Audit:** Run `python -B -m pytest -v test_mhc_op16.py` (`6/6` tests covering raw SHA-256 pins, zero 9-mer and allele overlap across all 10 splits, AST zero-TabPFN compliance, exact offline NPZ replay across all 100 model-splits, exact `0.000000e+00` hostile `+1e9` drift, shuffled nulls, and clean text/security hygiene).
