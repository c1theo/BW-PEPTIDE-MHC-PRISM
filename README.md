# BW-PEPTIDE-MHC-PRISM

**Commercial-Permissive Quantitative Human HLA Class-I Neoantigen Peptide-MHC Binding Affinity Prediction & Split-Conformal Vaccine Screening**  
Author: Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`)  
License: MIT (Code) / CC-BY-4.0 (Report) / 100% Commercial-Permissive Weights (ZERO `TabPFN v2.5`)

## Headline Results (Official OpenVax MHCflurry / IEDB, `169,779` Pairs, `130` Human HLA-A/B/C Alleles, `39,229` Peptides, `10` Zero-Overlap Splits)

- **2-Regime Macro Performance (`Cold-Peptide` [0 Shared 9-mer Cores] + `Cold-Allele` [0 Shared HLA Alleles], 5 Seeds Each):**
  - **Mean Clinical Binder AUROC (`<= 500 nM`):** **`0.8676`** (`Cold-Peptide 0.9263`, `Cold-Allele 0.8089`)
  - **Mean Quantitative Log-IC50 RMSE / Pearson `r`:** **`0.1906` / `0.6830`**
  - **Mean Clinical Binder AUPRC / Top-1% Enrichment:** **`0.7292` / `EF1% = 3.40x`** (`EF5% = 3.22x`)
- **OP-16 Zero-Leakage & Conformal Guarantees:**
  - **`0/5`** Cold-Peptide exact & 9-mer core overlap, **`0/5`** Cold-Allele overlap
  - **`0.000000e+00`** live hostile `+1e9` test-label corruption drift
  - **`89.21%`** validation-calibrated Split-Conformal `90%` empirical coverage

## Quick Verification

```bash
python -B -m pytest -v test_mhc_op16.py
```

See [BW_PEPTIDE_MHC_PRISM_REPORT.md](BW_PEPTIDE_MHC_PRISM_REPORT.md) and `results/bw_mhc_prism_dashboard.png` for complete tables, ablations, and honest scientific disclosures.
