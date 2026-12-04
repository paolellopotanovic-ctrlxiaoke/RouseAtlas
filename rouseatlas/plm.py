"""Leak-free pretrained protein language model (ESM-2 / ESM-C) cache and extractor.

Anti-leakage invariant:
  Before invoking any bidirectional pLM, every unknown residue (`~known_mask`) is
  replaced with the `<mask>` token. Cache keys are SHA-256 digests of the masked
  input string (`ALPHABET[tok]` where known else `'?'`), so self-attention inside
  the pLM can never observe or leak ground-truth IDR target identities into folded
  domain representations during Task 2, Task 3, or `--omni` inverse views.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import manifest
from .model import ALPHABET, RESIDUE_PARAMETERS


def masked_sequence_string(seq_tokens, known_mask=None):
    """Canonical string with '?' at unknown residues; returns None if nothing is known."""
    if isinstance(seq_tokens, torch.Tensor):
        seq_tokens = seq_tokens.detach().cpu().tolist()
    else:
        seq_tokens = [int(x) for x in seq_tokens]
    if known_mask is None:
        known = [True] * len(seq_tokens)
    elif isinstance(known_mask, torch.Tensor):
        known = [bool(x) for x in known_mask.detach().cpu().tolist()]
    else:
        known = [bool(x) for x in known_mask]
    if len(known) != len(seq_tokens) or not any(known):
        return None
    return "".join(ALPHABET[t] if ok else "?" for t, ok in zip(seq_tokens, known))


def plm_key(seq_tokens, known_mask=None):
    masked = masked_sequence_string(seq_tokens, known_mask)
    if masked is None:
        return None
    return hashlib.sha256(masked.encode("ascii")).hexdigest()[:32]


def cache_entry_path(cache_dir, key):
    return Path(cache_dir) / key[:2] / f"{key}.npy"


def infer_plm_dim(cache_dir):
    if cache_dir is None:
        return 0
    cache_dir = Path(cache_dir)
    meta = cache_dir / "meta.json"
    if meta.is_file():
        return int(json.loads(meta.read_text())["dim"])
    for npy in cache_dir.rglob("*.npy"):
        arr = np.load(npy, mmap_mode="r")
        if arr.ndim == 2:
            return int(arr.shape[1])
    raise ValueError(f"Could not infer pLM embedding dimension from {cache_dir}")


def load_plm_features(cache_dir, seq_tokens, known_mask, device, expected_dim=0):
    """Load leak-free [L, D] embedding for known positions; returns None when all unknown."""
    if cache_dir is None:
        return None
    key = plm_key(seq_tokens, known_mask)
    if key is None:
        return None
    path = cache_entry_path(cache_dir, key)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing pLM embedding {path} for masked sequence; run `python -m rouseatlas.plm extract`"
        )
    arr = np.load(path, allow_pickle=False)
    n = len(seq_tokens)
    if arr.ndim != 2 or arr.shape[0] != n or (expected_dim > 0 and arr.shape[1] != expected_dim):
        raise ValueError(f"Invalid pLM embedding shape {arr.shape} at {path}")
    feat = torch.as_tensor(arr, dtype=torch.float32, device=device)
    mask_t = (
        torch.ones(n, dtype=torch.bool, device=device)
        if known_mask is None
        else torch.as_tensor(known_mask, dtype=torch.bool, device=device)
    )
    return torch.where(mask_t[:, None], feat, 0.0)


def _mock_embed(masked_strings, dim):
    """Deterministic leak-free biophysical projection for offline unit testing."""
    props = np.asarray(RESIDUE_PARAMETERS, dtype=np.float32)
    aa_to_idx = {aa: i for i, aa in enumerate(ALPHABET)}
    rng = np.random.default_rng(20260404 + dim)
    proj = rng.standard_normal((24, dim)).astype(np.float32) / np.sqrt(24.0)
    ctx_proj = rng.standard_normal((dim, dim)).astype(np.float32) / np.sqrt(dim)
    outputs = []
    for s in masked_strings:
        n = len(s)
        raw = np.zeros((n, 24), dtype=np.float32)
        known = np.zeros(n, dtype=np.float32)
        for i, ch in enumerate(s):
            if ch != "?":
                idx = aa_to_idx[ch]
                raw[i, idx] = 1.0
                raw[i, 20:23] = props[idx]
                raw[i, 23] = 1.0
                known[i] = 1.0
        local = raw @ proj
        # Context pool uses strictly known positions (`?` contributes zero).
        denom = max(1.0, float(known.sum()))
        pooled = (local * known[:, None]).sum(axis=0, keepdims=True) / denom
        emb = np.tanh(local + (pooled @ ctx_proj)) * known[:, None]
        outputs.append(emb.astype(np.float16))
    return outputs


class HuggingFacePLM:
    """Wrapper for ESM-2 / ESM-C HuggingFace checkpoints with `<mask>` substitution."""

    def __init__(self, model_name, device="cuda"):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.model.eval().requires_grad_(False)
        self.mask_token = self.tokenizer.mask_token or "<mask>"
        self.dim = int(self.model.config.hidden_size)
        self.model_name = model_name

    @torch.no_grad()
    def encode(self, masked_strings):
        prompts = [
            "".join(self.mask_token if ch == "?" else ch for ch in s)
            for s in masked_strings
        ]
        batch = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=True,
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        use_amp = self.device.type == "cuda"
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.no_grad()
        with ctx:
            hidden = self.model(**batch).last_hidden_state.float().cpu().numpy()
        results = []
        for row_h, s in zip(hidden, masked_strings):
            # Strip BOS token at index 0 and slice exact residue count L.
            emb = row_h[1 : 1 + len(s)].copy()
            for idx, ch in enumerate(s):
                if ch == "?":
                    emb[idx] = 0.0
            results.append(emb.astype(np.float16))
        return results


def extract_manifest_embeddings(
    manifest_paths,
    cache_dir,
    model_name="facebook/esm2_t33_650M_UR50D",
    device="cuda",
    batch_size=16,
):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for mpath in manifest_paths:
        rows = manifest(mpath)
        for row in rows:
            with np.load(row["path"], allow_pickle=False) as d:
                seq = d["seq_target"]
                full_str = masked_sequence_string(seq, None)
                if full_str is not None:
                    jobs[plm_key(seq, None)] = full_str
                if "region_id" in d:
                    reg = d["region_id"]
                    if (reg > 0).any() and (reg == 0).any():
                        dom_known = reg > 0
                        dom_str = masked_sequence_string(seq, dom_known)
                        if dom_str is not None:
                            jobs[plm_key(seq, dom_known)] = dom_str

    pending = [
        (k, s) for k, s in sorted(jobs.items(), key=lambda kv: len(kv[1]))
        if not cache_entry_path(cache_dir, k).is_file()
    ]
    if model_name.startswith("mock_"):
        dim = int(model_name.split("_", 1)[1])
        encoder = lambda strs: _mock_embed(strs, dim)
    else:
        hf = HuggingFacePLM(model_name, device=device)
        dim = hf.dim
        encoder = hf.encode

    written = 0
    print(json.dumps({"event": "cache_jobs", "unique_views": len(jobs), "pending": len(pending)}), flush=True)
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        keys = [k for k, _ in chunk]
        strs = [s for _, s in chunk]
        def encode_adaptive(strings):
            try:
                return encoder(strings)
            except torch.cuda.OutOfMemoryError:
                if len(strings) == 1:
                    raise
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                middle = len(strings) // 2
                return encode_adaptive(strings[:middle]) + encode_adaptive(strings[middle:])
        embs = encode_adaptive(strs)
        for k, emb in zip(keys, embs):
            dst = cache_entry_path(cache_dir, k)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f"{dst.stem}.tmp.npy")
            np.save(tmp, emb)
            tmp.replace(dst)
            written += 1
        if start % (batch_size * 100) == 0:
            print(json.dumps({"event": "cache_progress", "written": written, "pending": len(pending)}), flush=True)

    meta = {
        "model": model_name,
        "dim": dim,
        "total_unique_views": len(jobs),
        "newly_written": written,
        "anti_leakage": "unknown_idr_replaced_with_mask_before_plm",
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--manifest", nargs="+", required=True, type=Path)
    ex.add_argument("--cache-dir", required=True, type=Path)
    ex.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ex.add_argument("--batch-size", type=int, default=16)
    ex.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = p.parse_args()
    summary = extract_manifest_embeddings(
        args.manifest,
        args.cache_dir,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
