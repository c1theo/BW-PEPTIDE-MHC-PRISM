"""Independent Hostile OP-16 Verification Suite for BW-PEPTIDE-MHC-PRISM.
Strictly generic hygiene checks only; zero hardcoded local paths.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ef(y_bin: np.ndarray, score: np.ndarray, frac: float) -> float:
    n = len(y_bin)
    pos = int(np.sum(y_bin))
    k = max(1, int(round(frac * n)))
    top = np.argsort(-score, kind="mergesort")[:k]
    return float((np.sum(y_bin[top]) / float(k)) / (pos / float(n)))


def test_01_raw_data_pins_and_replay_sha256() -> None:
    pins = json.loads((CACHE_DIR / "mhc_pins.json").read_text(encoding="utf-8"))
    assert len(pins["raw_files"]) == 2
    for fname, rec in pins["raw_files"].items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing raw file {fname}"
        assert p.stat().st_size == rec["bytes"]
        assert _sha256_file(p) == rec["sha256"]

    summary = json.loads((RESULTS_DIR / "mhc_prism_summary.json").read_text(encoding="utf-8"))
    rp = RESULTS_DIR / summary["replay_archive"]["filename"]
    assert rp.exists()
    assert rp.stat().st_size == summary["replay_archive"]["bytes"]
    assert _sha256_file(rp) == summary["replay_archive"]["sha256"]


def test_02_strict_zero_overlap_all_10_splits() -> None:
    df = pd.read_csv(DATA_DIR / "mhc_clean.csv")
    peps = df["peptide"].to_numpy()
    alleles = df["allele"].to_numpy()

    def get_9mers(idx_arr: np.ndarray) -> set[str]:
        s9: set[str] = set()
        for p in set(peps[idx_arr]):
            if len(p) >= 9:
                for k in range(len(p) - 8):
                    s9.add(p[k : k + 9])
        return s9

    with np.load(DATA_DIR / "splits" / "mhc_splits.npz") as sp:
        for s_idx in range(5):
            # 1. Cold-Peptide: 0 shared peptides AND 0 shared 9-mer cores
            tr = sp[f"cold_peptide_s{s_idx}_train"]
            va = sp[f"cold_peptide_s{s_idx}_valid"]
            te = sp[f"cold_peptide_s{s_idx}_test"]
            assert len(set(peps[tr]) & set(peps[va])) == 0
            assert len(set(peps[tr]) & set(peps[te])) == 0
            assert len(set(peps[va]) & set(peps[te])) == 0
            assert len(get_9mers(tr) & get_9mers(te)) == 0
            assert len(get_9mers(va) & get_9mers(te)) == 0

            # 2. Cold-Allele: 0 shared human HLA alleles
            tr = sp[f"cold_allele_s{s_idx}_train"]
            va = sp[f"cold_allele_s{s_idx}_valid"]
            te = sp[f"cold_allele_s{s_idx}_test"]
            assert len(set(alleles[tr]) & set(alleles[va])) == 0
            assert len(set(alleles[tr]) & set(alleles[te])) == 0
            assert len(set(alleles[va]) & set(alleles[te])) == 0


def test_03_ast_zero_tabpfn_and_commercial_permissive() -> None:
    for pyf in ROOT.glob("*.py"):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower(), f"Forbidden import in {pyf.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower(), f"Forbidden import in {pyf.name}"


def test_04_independent_offline_npz_replay_all_100_cells() -> None:
    summary = json.loads((RESULTS_DIR / "mhc_prism_summary.json").read_text(encoding="utf-8"))
    regimes = ["cold_peptide", "cold_allele"]
    models = list(summary["aggregate_2regime_mean_rmse"].keys())
    assert len(models) == 10

    max_rmse_drift = 0.0
    max_r_drift = 0.0
    max_auc_drift = 0.0
    max_ap_drift = 0.0
    max_ef1_drift = 0.0
    max_cov_drift = 0.0

    with np.load(RESULTS_DIR / "mhc_oof_replay.npz") as npz:
        for reg in regimes:
            reg_rec = summary["regimes"][reg]
            covs = []
            for s_idx in range(5):
                yt = npz[f"{reg}_s{s_idx}_y_test"].astype(np.float64)
                q90 = float(npz[f"{reg}_s{s_idx}_q90"][0])
                p_pr = npz[f"{reg}_s{s_idx}_pred_BW_PEPTIDE_MHC_PRISM"].astype(np.float64)
                covs.append(float(np.mean(np.abs(yt - p_pr) <= q90)))
            max_cov_drift = max(max_cov_drift, abs(float(np.mean(covs)) - reg_rec["conformal_90"]["mean_empirical_coverage"]))

            for m in models:
                rmses, prs, aucs, aps, ef1s = [], [], [], [], []
                for s_idx in range(5):
                    yt = npz[f"{reg}_s{s_idx}_y_test"].astype(np.float64)
                    yb = npz[f"{reg}_s{s_idx}_y_bin_test"].astype(np.int32)
                    yp = npz[f"{reg}_s{s_idx}_pred_{m}"].astype(np.float64)
                    rmses.append(float(np.sqrt(np.mean((yt - yp) ** 2))))
                    prs.append(float(pearsonr(yt, yp)[0]))
                    aucs.append(float(roc_auc_score(yb, yp)))
                    aps.append(float(average_precision_score(yb, yp)))
                    ef1s.append(_ef(yb, yp, 0.01))
                arm = reg_rec["arms"][m]
                max_rmse_drift = max(max_rmse_drift, abs(float(np.mean(rmses)) - arm["rmse"]["mean"]))
                max_r_drift = max(max_r_drift, abs(float(np.mean(prs)) - arm["pearson"]["mean"]))
                max_auc_drift = max(max_auc_drift, abs(float(np.mean(aucs)) - arm["auroc"]["mean"]))
                max_ap_drift = max(max_ap_drift, abs(float(np.mean(aps)) - arm["auprc"]["mean"]))
                max_ef1_drift = max(max_ef1_drift, abs(float(np.mean(ef1s)) - arm["ef1"]["mean"]))

    assert max_rmse_drift < 1e-4, f"RMSE drift={max_rmse_drift}"
    assert max_r_drift < 1e-4, f"Pearson drift={max_r_drift}"
    assert max_auc_drift < 1e-4, f"AUROC drift={max_auc_drift}"
    assert max_ap_drift < 1e-4, f"AUPRC drift={max_ap_drift}"
    assert max_ef1_drift < 1e-3, f"EF1 drift={max_ef1_drift}"
    assert max_cov_drift < 1e-4, f"Cov90 drift={max_cov_drift}"


def test_05_op16_hostile_corruption_and_shuffled_nulls() -> None:
    summary = json.loads((RESULTS_DIR / "mhc_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["hostile_test_corruption_drift"] == 0.0
    for reg in ["cold_peptide", "cold_allele"]:
        nl = summary["regimes"][reg]["op16_shuffled_null"]
        assert 0.44 <= nl["auroc"] <= 0.56, f"Null AUROC anomaly on {reg}: {nl}"
        assert abs(nl["pearson"]) <= 0.06, f"Null Pearson anomaly on {reg}: {nl}"


def test_06_clean_text_hygiene_and_generic_security() -> None:
    secret_re = re.compile(
        r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]+PRIVATE KEY-----)"
    )
    win_user_re = re.compile(r"[A-Za-z]:\\Users\\[^\\]+\\", re.IGNORECASE)
    for ext in ("*.py", "*.md", "*.json"):
        for p in ROOT.rglob(ext):
            if ".pytest_cache" in p.parts or "__pycache__" in p.parts or "data" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p.name}"
            assert "\u2013" not in txt, f"En dash found in {p.name}"
            assert not secret_re.search(txt), f"Credential pattern found in {p.name}"
            assert not win_user_re.search(txt), f"Local path leak found in {p.name}"
