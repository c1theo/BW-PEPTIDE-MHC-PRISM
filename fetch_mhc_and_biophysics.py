"""Prepare authentic official OpenVax MHCflurry / IEDB Curated Quantitative
Human HLA Class-I (HLA-A / HLA-B / HLA-C) Peptide-MHC Binding Affinity Corpus
(169,779 unique (allele, peptide) pairs across 130 human HLA alleles and 39,229
unique 8..14-mer canonical peptides) with canonical 34-residue NetMHCpan MHC
binding-pocket pseudo-sequences, anchor-aligned BLOSUM62/Atchley/hydropathy
structural biophysics, and strict 5-seed zero-overlap Cold-Peptide (0 shared
peptides AND 0 shared 9-mer cores) and Cold-Allele (0 shared HLA alleles) splits.

100% commercial-permissive (Apache-2.0 / MIT / BSD-3). Zero em/en dashes.
"""
from __future__ import annotations

import bz2
import hashlib
import io
import json
import os
import tarfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"
CACHE_DIR = ROOT / "cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "allele_sequences.20231025.tar.bz2": "https://github.com/openvax/mhcflurry/releases/download/pre-2.1/allele_sequences.20231025.tar.bz2",
    "data_curated.20231023.tar.bz2": "https://github.com/openvax/mhcflurry/releases/download/pre-2.1/data_curated.20231023.tar.bz2",
}

SEEDS = [42, 137, 256, 512, 1024]
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}

# Standard BLOSUM62 matrix rows in AA_ORDER (normalized by 1/5.0)
BLOSUM62_RAW = {
    "A": [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],
    "C": [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    "D": [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],
    "E": [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],
    "F": [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],
    "G": [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],
    "H": [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],
    "I": [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],
    "K": [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],
    "L": [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],
    "M": [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],
    "N": [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],
    "P": [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],
    "Q": [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],
    "R": [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],
    "S": [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],
    "T": [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],
    "V": [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],
    "W": [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],
    "Y": [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],
}

# Atchley et al. (PNAS 2005) 5 amino-acid biophysical factors + Kyte-Doolittle hydropathy + side-chain volume (normalized)
ATCHLEY_PHY = {
    "A": [-0.591, -1.302, -0.733,  1.570, -0.146,  0.400, -0.750],
    "C": [-1.343,  0.465, -0.862, -1.020, -0.255,  0.556, -0.450],
    "D": [ 1.050,  0.302, -3.656, -0.259, -3.242, -0.778, -0.400],
    "E": [ 1.357, -1.453,  1.477,  0.113, -0.837, -0.778, -0.020],
    "F": [-1.006, -0.590,  1.891, -0.397,  0.412,  0.622,  0.900],
    "G": [-0.384,  1.652,  1.330,  1.045,  2.064, -0.089, -1.200],
    "H": [ 0.336, -0.417, -1.673, -1.474, -0.078, -0.711,  0.250],
    "I": [-1.239, -0.547,  2.131,  0.393,  0.816,  1.000,  0.550],
    "K": [ 1.831, -0.561,  0.533, -0.277,  1.648, -0.867,  0.580],
    "L": [-1.019, -0.987, -1.505,  1.266, -0.912,  0.844,  0.550],
    "M": [-0.663, -1.524,  2.219, -1.005,  1.212,  0.422,  0.480],
    "N": [ 0.945,  0.828,  1.299, -0.169,  0.933, -0.778, -0.300],
    "P": [ 0.189,  2.081, -1.628,  0.421, -1.392, -0.356, -0.380],
    "Q": [ 0.931, -0.179, -3.005, -0.503, -1.853, -0.778,  0.100],
    "R": [ 1.538, -0.055,  1.502,  0.440,  2.897, -1.000,  0.720],
    "S": [-0.228,  1.399, -4.760,  0.670, -2.647, -0.178, -0.720],
    "T": [-0.032,  0.326,  2.213,  0.908,  1.313, -0.156, -0.350],
    "V": [-1.337, -0.279, -0.544,  1.242, -1.262,  0.933,  0.080],
    "W": [-0.595,  0.009,  0.672, -2.128, -0.184, -0.200,  1.450],
    "Y": [ 0.260,  0.830,  3.097, -0.838,  1.512, -0.289,  0.950],
}

AA_EMB = np.zeros((21, 27), dtype=np.float32)  # index 20 = padding/unknown
for ch, idx in AA_TO_IDX.items():
    AA_EMB[idx, :20] = np.asarray(BLOSUM62_RAW[ch], dtype=np.float32) / 5.0
    AA_EMB[idx, 20:] = np.asarray(ATCHLEY_PHY[ch], dtype=np.float32)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_allele(a: str) -> str:
    return str(a).replace("*", "").replace(":", "")


def encode_peptides(peptides: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode each unique peptide into:
      1) seq_idx: (N, 14) int8 padded residue indices (for GPU CNN & Cross-Attention)
      2) aligned_bio: (N, 7*27 + 7 + 20 = 216) float32 MHC cleft anchor-aligned tensor
         Positions: [P1, P2(B-pocket), P3, P_mid(mean interior), P_{L-2}, P_{L-1}, P_Omega(F-pocket)]
         + 7-d length one-hot (8..14) + 20-d global AAC.
      3) anchor_phy: (N, 14) float32 explicit P2 (7-d) & P_Omega (7-d) Atchley+KD+Vol descriptors
    """
    n = len(peptides)
    seq_idx = np.full((n, 14), 20, dtype=np.int8)
    aligned = np.zeros((n, 7 * 27 + 7 + 20), dtype=np.float32)
    anchor_phy = np.zeros((n, 14), dtype=np.float32)

    for i, pep in enumerate(peptides):
        L = len(pep)
        idxs = [AA_TO_IDX.get(ch, 20) for ch in pep]
        seq_idx[i, :L] = idxs
        embs = AA_EMB[idxs]  # (L, 27)

        # Anchor-aligned 7 slots
        p1 = embs[0]
        p2 = embs[1]
        p3 = embs[2]
        p_mid = np.mean(embs[3 : L - 3], axis=0) if L > 6 else embs[L // 2]
        pm2 = embs[L - 3]
        pm1 = embs[L - 2]
        p_om = embs[L - 1]
        aligned[i, : 7 * 27] = np.concatenate([p1, p2, p3, p_mid, pm2, pm1, p_om])

        # Length one-hot (8..14)
        if 8 <= L <= 14:
            aligned[i, 7 * 27 + (L - 8)] = 1.0

        # Global AAC (20-d)
        for idx in idxs:
            if idx < 20:
                aligned[i, 7 * 27 + 7 + idx] += 1.0 / float(L)

        # Explicit P2 & P_Omega Atchley+KD+Vol (14-d) for B/F pocket compatibility
        anchor_phy[i, :7] = p2[20:]
        anchor_phy[i, 7:] = p_om[20:]

    return seq_idx, aligned, anchor_phy


def encode_alleles(pseudoseqs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode each unique 34-residue NetMHCpan HLA binding-pocket pseudo-sequence into:
      1) pseq_idx: (M, 34) int8 residue indices (for GPU CNN & Cross-Attention)
      2) pseq_flat: (M, 34*27 = 918) float32 flattened BLOSUM62 + Atchley + KD + Vol
      3) bf_pocket: (M, 14) float32 B-pocket (first 12 contact residues) & F-pocket (last 12 contact residues)
         mean Atchley + KD + Vol profiles
    """
    m = len(pseudoseqs)
    pseq_idx = np.full((m, 34), 20, dtype=np.int8)
    pseq_flat = np.zeros((m, 34 * 27), dtype=np.float32)
    bf_pocket = np.zeros((m, 14), dtype=np.float32)

    for i, ps in enumerate(pseudoseqs):
        idxs = [AA_TO_IDX.get(ch, 20) for ch in ps[:34]]
        pseq_idx[i, : len(idxs)] = idxs
        embs = AA_EMB[idxs]  # (34, 27)
        pseq_flat[i] = embs.reshape(-1)
        # B-pocket contact cluster (first 12) and F-pocket contact cluster (last 12)
        bf_pocket[i, :7] = np.mean(embs[:12, 20:], axis=0)
        bf_pocket[i, 7:] = np.mean(embs[-12:, 20:], axis=0)

    return pseq_idx, pseq_flat, bf_pocket


def build_9mer_zero_overlap_groups(peptides: list[str]) -> np.ndarray:
    """Union-Find connected components linking any two peptides sharing ANY 9-mer substring
    (or exact 8-mer for 8-mers). Guarantees 0 shared peptides AND 0 shared 9-mer cores
    across train/valid/test splits!"""
    n = len(peptides)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    kmer_first: dict[str, int] = {}
    for i, pep in enumerate(peptides):
        L = len(pep)
        if L >= 9:
            for s in range(L - 8):
                km = pep[s : s + 9]
                if km in kmer_first:
                    union(i, kmer_first[km])
                else:
                    kmer_first[km] = i
        else:
            if pep in kmer_first:
                union(i, kmer_first[pep])
            else:
                kmer_first[pep] = i

    roots = [find(i) for i in range(n)]
    uniq_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    return np.asarray([uniq_roots[r] for r in roots], dtype=np.int32)


def make_splits(df: pd.DataFrame, pep_groups: np.ndarray) -> dict:
    """Build 2 strict zero-overlap 5-seed split regimes:
      1. cold_peptide: 70/10/20 grouped by 9-mer Union-Find connected components
         (0 shared exact peptides AND 0 shared 9-mer cores!)
      2. cold_allele:  70/10/20 grouped by exact HLA allele (stratified across HLA-A/B/C)
         (0 shared HLA alleles between train/valid/test!)
    """
    pep_idx = df["pep_idx"].to_numpy()
    row_group = pep_groups[pep_idx]
    uniq_groups = np.unique(row_group)

    alleles = df["allele"].to_numpy()
    uniq_alleles = sorted(df["allele"].unique())
    a_by_locus = {
        "HLA-A": [a for a in uniq_alleles if a.startswith("HLA-A")],
        "HLA-B": [a for a in uniq_alleles if a.startswith("HLA-B")],
        "HLA-C": [a for a in uniq_alleles if a.startswith("HLA-C")],
    }

    peps_arr = df["peptide"].to_numpy()
    y_bind = df["y_binder"].to_numpy()

    out_arrays = {}
    split_meta = {"cold_peptide": [], "cold_allele": []}

    for s_idx, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)

        # 1. Cold-Peptide (9-mer connected components)
        perm_g = rng.permutation(uniq_groups)
        n_tr = int(round(0.70 * len(perm_g)))
        n_va = int(round(0.10 * len(perm_g)))
        tr_g = set(perm_g[:n_tr])
        va_g = set(perm_g[n_tr : n_tr + n_va])
        te_g = set(perm_g[n_tr + n_va :])
        tr_idx = np.where(np.isin(row_group, list(tr_g)))[0]
        va_idx = np.where(np.isin(row_group, list(va_g)))[0]
        te_idx = np.where(np.isin(row_group, list(te_g)))[0]

        # Strict assertion: 0 shared peptides AND 0 shared 9-mers
        def get_9mers(idx_arr):
            s9 = set()
            for p in set(peps_arr[idx_arr]):
                if len(p) >= 9:
                    for k in range(len(p) - 8):
                        s9.add(p[k : k + 9])
            return s9

        assert len(set(peps_arr[tr_idx]) & set(peps_arr[te_idx])) == 0
        assert len(set(peps_arr[va_idx]) & set(peps_arr[te_idx])) == 0
        assert len(get_9mers(tr_idx) & get_9mers(te_idx)) == 0
        assert len(get_9mers(va_idx) & get_9mers(te_idx)) == 0

        out_arrays[f"cold_peptide_s{s_idx}_train"] = tr_idx.astype(np.int32)
        out_arrays[f"cold_peptide_s{s_idx}_valid"] = va_idx.astype(np.int32)
        out_arrays[f"cold_peptide_s{s_idx}_test"] = te_idx.astype(np.int32)
        split_meta["cold_peptide"].append({
            "seed": seed,
            "n_train": int(len(tr_idx)),
            "n_valid": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "test_binders": int(np.sum(y_bind[te_idx])),
            "test_binder_rate_pct": round(100.0 * float(np.mean(y_bind[te_idx])), 2),
        })

        # 2. Cold-Allele (stratified by HLA-A / HLA-B / HLA-C, strictly 0 allele overlap)
        tr_a, va_a, te_a = [], [], []
        for loc, alist in a_by_locus.items():
            pa = list(rng.permutation(alist))
            k_tr = max(1, int(round(0.70 * len(pa))))
            k_va = max(1, int(round(0.10 * len(pa))))
            tr_a.extend(pa[:k_tr])
            va_a.extend(pa[k_tr : k_tr + k_va])
            te_a.extend(pa[k_tr + k_va :])
        tr_a_idx = np.where(np.isin(alleles, tr_a))[0]
        va_a_idx = np.where(np.isin(alleles, va_a))[0]
        te_a_idx = np.where(np.isin(alleles, te_a))[0]

        assert len(set(alleles[tr_a_idx]) & set(alleles[va_a_idx])) == 0
        assert len(set(alleles[tr_a_idx]) & set(alleles[te_a_idx])) == 0
        assert len(set(alleles[va_a_idx]) & set(alleles[te_a_idx])) == 0

        out_arrays[f"cold_allele_s{s_idx}_train"] = tr_a_idx.astype(np.int32)
        out_arrays[f"cold_allele_s{s_idx}_valid"] = va_a_idx.astype(np.int32)
        out_arrays[f"cold_allele_s{s_idx}_test"] = te_a_idx.astype(np.int32)
        split_meta["cold_allele"].append({
            "seed": seed,
            "n_train": int(len(tr_a_idx)),
            "n_valid": int(len(va_a_idx)),
            "n_test": int(len(te_a_idx)),
            "n_test_alleles": int(len(te_a)),
            "test_binders": int(np.sum(y_bind[te_a_idx])),
            "test_binder_rate_pct": round(100.0 * float(np.mean(y_bind[te_a_idx])), 2),
        })

    for reg in ["cold_peptide", "cold_allele"]:
        st = split_meta[reg]
        print(
            f"[split] {reg}: mean n_tr={np.mean([r['n_train'] for r in st]):.0f}, "
            f"n_va={np.mean([r['n_valid'] for r in st]):.0f}, "
            f"n_te={np.mean([r['n_test'] for r in st]):.0f}, "
            f"mean test binders(<=500nM)={np.mean([r['test_binders'] for r in st]):.0f} "
            f"({np.mean([r['test_binder_rate_pct'] for r in st]):.2f}%)"
        )

    np.savez_compressed(SPLIT_DIR / "mhc_splits.npz", **out_arrays)
    return split_meta


def main() -> None:
    t0 = time.time()
    pins = {}
    for fn, url in SOURCES.items():
        dst = DATA_DIR / fn
        if not dst.exists():
            print(f"[fetch] Downloading {fn} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                dst.write_bytes(r.read())
        pins[fn] = {
            "url": url,
            "bytes": int(dst.stat().st_size),
            "sha256": sha256_file(dst),
        }
        print(f"[pin] {fn}: {pins[fn]['bytes']:,} B | sha256={pins[fn]['sha256'][:16]}...")

    # 1. Load canonical 34-residue NetMHCpan binding-pocket pseudo-sequences
    with tarfile.open(DATA_DIR / "allele_sequences.20231025.tar.bz2", "r:bz2") as tf:
        pseq_df = pd.read_csv(tf.extractfile("class1_pseudosequences.csv"))
    pseq_map = dict(zip(pseq_df["allele"].astype(str).map(norm_allele), pseq_df["pseudosequence"].astype(str)))

    # 2. Load curated quantitative IEDB / MHCflurry affinity CSV
    with tarfile.open(DATA_DIR / "data_curated.20231023.tar.bz2", "r:bz2") as tf:
        raw_csv = bz2.decompress(tf.extractfile("curated_training_data.affinity.csv.bz2").read())
    df_raw = pd.read_csv(io.BytesIO(raw_csv))

    hla = df_raw[df_raw["allele"].astype(str).str.startswith(("HLA-A*", "HLA-B*", "HLA-C*"))].copy()
    hla["allele_norm"] = hla["allele"].map(norm_allele)
    hla["plen"] = hla["peptide"].astype(str).str.len()
    hla = hla[
        hla["plen"].between(8, 14)
        & hla["peptide"].astype(str).str.match("^[ACDEFGHIKLMNPQRSTVWY]+$")
        & hla["allele_norm"].isin(pseq_map)
        & np.isfinite(hla["measurement_value"].astype(float))
        & (hla["measurement_value"].astype(float) > 0.0)
    ].copy()

    # Canonical log-affinity transformation: y_score = clip(1 - log(IC50) / log(50000), 0, 1)
    # Deduplicate replicate (allele, peptide) measurements via geometric mean of IC50
    hla["log_ic50"] = np.log(np.clip(hla["measurement_value"].astype(np.float64), 1.0, 50000.0))
    df_clean = (
        hla.groupby(["allele", "allele_norm", "peptide"], as_index=False)["log_ic50"]
        .mean()
        .sort_values(["allele", "peptide"])
        .reset_index(drop=True)
    )
    df_clean["ic50_nm"] = np.exp(df_clean["log_ic50"])
    df_clean["y_score"] = np.clip(1.0 - df_clean["log_ic50"] / np.log(50000.0), 0.0, 1.0)
    df_clean["y_binder"] = (df_clean["ic50_nm"] <= 500.0).astype(np.int8)
    df_clean["plen"] = df_clean["peptide"].str.len().astype(np.int8)

    uniq_peps = sorted(df_clean["peptide"].unique())
    uniq_alleles = sorted(df_clean["allele"].unique())
    pep_to_idx = {p: i for i, p in enumerate(uniq_peps)}
    allele_to_idx = {a: i for i, a in enumerate(uniq_alleles)}

    df_clean["pep_idx"] = df_clean["peptide"].map(pep_to_idx).astype(np.int32)
    df_clean["allele_idx"] = df_clean["allele"].map(allele_to_idx).astype(np.int32)
    df_clean.to_csv(DATA_DIR / "mhc_clean.csv", index=False)

    # Save unique allele table + 34-residue pseudo-sequences
    allele_pseqs = [pseq_map[norm_allele(a)] for a in uniq_alleles]
    pd.DataFrame({"allele": uniq_alleles, "pseudosequence": allele_pseqs}).to_csv(
        CACHE_DIR / "alleles_130.csv", index=False
    )
    (CACHE_DIR / "unique_peptides.txt").write_text("\n".join(uniq_peps) + "\n", encoding="utf-8")

    # 3. Compute strictly sequence-intrinsic biophysical tensors
    pep_seq_idx, pep_aligned, pep_anchor = encode_peptides(uniq_peps)
    np.savez_compressed(
        CACHE_DIR / "peptide_biophysics.npz",
        seq_idx=pep_seq_idx,
        aligned_bio=pep_aligned,
        anchor_phy=pep_anchor,
    )
    al_seq_idx, al_flat, al_bf = encode_alleles(allele_pseqs)
    np.savez_compressed(
        CACHE_DIR / "allele_biophysics.npz",
        pseq_idx=al_seq_idx,
        pseq_flat=al_flat,
        bf_pocket=al_bf,
    )
    print(f"[bio] peptides={len(uniq_peps):,} aligned={pep_aligned.shape} | alleles={len(uniq_alleles)} flat={al_flat.shape}")

    # 4. Build 9-mer connected-component groups and 10 strict zero-overlap splits
    pep_groups = build_9mer_zero_overlap_groups(uniq_peps)
    print(f"[9mer-UF] {len(uniq_peps):,} unique peptides -> {len(np.unique(pep_groups)):,} disjoint 9-mer clusters")
    split_meta = make_splits(df_clean, pep_groups)

    # 5. Pin metadata in cache/mhc_pins.json
    locus_counts = df_clean["allele"].str[:5].value_counts().to_dict()
    meta = {
        "benchmark": "Official OpenVax MHCflurry / IEDB Curated Quantitative Human HLA Class-I (HLA-A/B/C) Peptide-MHC Binding Affinity Suite",
        "raw_files": pins,
        "corpus": {
            "raw_affinity_rows": int(len(df_raw)),
            "matched_human_hla_rows": int(len(hla)),
            "deduplicated_pairs": int(len(df_clean)),
            "unique_peptides": int(len(uniq_peps)),
            "unique_9mer_clusters": int(len(np.unique(pep_groups))),
            "unique_alleles": int(len(uniq_alleles)),
            "pseudosequence_length": 34,
            "locus_pair_counts": {str(k): int(v) for k, v in locus_counts.items()},
            "binders_le_500nm": int(df_clean["y_binder"].sum()),
            "binder_rate_pct": round(100.0 * float(df_clean["y_binder"].mean()), 2),
            "y_score_mean": round(float(df_clean["y_score"].mean()), 4),
            "y_score_std": round(float(df_clean["y_score"].std()), 4),
        },
        "seeds": SEEDS,
        "splits": split_meta,
    }
    (CACHE_DIR / "mhc_pins.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Prepared MHCflurry/IEDB HLA-I corpus + biophysics + 10 splits in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
