"""Extract strictly sequence-intrinsic commercial-permissive Meta AI ESM-2
(facebook/esm2_t12_35M_UR50D, MIT license) embeddings on local RTX 4060 GPU for:
  - All 39,229 unique canonical human HLA-I peptides (8..14-mers):
      480-d mean-pooled + 480-d anchor-pooled (0.5*(P2 + P_Omega)) = 960-d (float16)
  - All 130 unique human HLA Class-I 34-residue NetMHCpan binding-pocket pseudo-sequences:
      480-d mean-pooled + 480-d std-pooled = 960-d (float32)

100% commercial-permissive weights (MIT). Zero TabPFN v2.5. Zero label/split access.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
MODEL_ID = "facebook/esm2_t12_35M_UR50D"


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[esm2] Loading {MODEL_ID} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModel.from_pretrained(MODEL_ID).to(device)
    mdl.eval()

    # 1. Embed all 130 HLA 34-residue binding-pocket pseudo-sequences
    al_df = pd.read_csv(CACHE_DIR / "alleles_130.csv")
    pseqs = list(al_df["pseudosequence"].astype(str))
    al_mean, al_std = [], []
    with torch.no_grad():
        for i in range(0, len(pseqs), 64):
            batch = pseqs[i : i + 64]
            enc = tok(batch, padding=True, truncation=True, max_length=40, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = mdl(**enc).last_hidden_state.float()  # (B, T, 480)
            # Exclude BOS (pos 0) and EOS (last active token)
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0
            lengths = enc["attention_mask"].sum(dim=1)
            for b in range(len(batch)):
                eos_pos = int(lengths[b].item()) - 1
                if eos_pos > 0:
                    mask[b, eos_pos] = 0
            mf = mask.unsqueeze(-1).float()
            denom = mf.sum(dim=1).clamp(min=1.0)
            mu = (out * mf).sum(dim=1) / denom
            var = (((out - mu.unsqueeze(1)) ** 2) * mf).sum(dim=1) / denom
            sd = torch.sqrt(var.clamp(min=1e-8))
            al_mean.append(mu.cpu().numpy())
            al_std.append(sd.cpu().numpy())
    al_emb = np.hstack([np.vstack(al_mean), np.vstack(al_std)]).astype(np.float32)
    print(f"[esm2] Alleles embedded: shape={al_emb.shape} in {time.time() - t0:.1f}s", flush=True)

    # 2. Embed all 39,229 unique peptides (8..14-mers) with mean + anchor (P2, P_Omega) pooling
    t1 = time.time()
    peps = [l.strip() for l in (CACHE_DIR / "unique_peptides.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(peps)
    pep_emb = np.zeros((n, 960), dtype=np.float16)
    bs = 512
    with torch.no_grad():
        for i in range(0, n, bs):
            batch = peps[i : i + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=18, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = mdl(**enc).last_hidden_state.float()  # (B, T, 480)
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0
            lengths = enc["attention_mask"].sum(dim=1)
            p2_vecs = out[:, 2, :]  # token 0=BOS, token 1=P1, token 2=P2!
            pom_vecs = torch.zeros_like(p2_vecs)
            for b in range(len(batch)):
                eos_pos = int(lengths[b].item()) - 1
                if eos_pos > 0:
                    mask[b, eos_pos] = 0
                    pom_vecs[b] = out[b, eos_pos - 1, :]  # P_Omega = residue right before EOS
            mf = mask.unsqueeze(-1).float()
            mu = (out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            anc = 0.5 * (p2_vecs + pom_vecs)
            pep_emb[i : i + len(batch), :480] = mu.cpu().numpy().astype(np.float16)
            pep_emb[i : i + len(batch), 480:] = anc.cpu().numpy().astype(np.float16)
            if (i // bs) % 25 == 0:
                print(f"  [esm2] peptides {i + len(batch):,}/{n:,} ({time.time() - t1:.1f}s)", flush=True)

    np.savez_compressed(CACHE_DIR / "mhc_esm2_35m.npz", allele_esm2=al_emb, peptide_esm2=pep_emb)
    del mdl, tok
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"[done] Saved cache/mhc_esm2_35m.npz (alleles={al_emb.shape}, peptides={pep_emb.shape}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
