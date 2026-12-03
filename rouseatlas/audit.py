"""Paired, retrospective comparison of results from frozen experiment cells."""

import json
from pathlib import Path

import numpy as np

MATCH = (
    "task",
    "split_hash",
    "frame_manifest_hash",
    "seed",
    "train_tokens",
    "nfe",
    "slots",
)
REQUIRED = ("cell_id", "group", "parameter_count", *MATCH)


def compare(first, second, metric, parameter_tolerance=0.05):
    """Bootstrap independent groups; require matching evaluation and training budgets."""
    if not 0 <= parameter_tolerance < 1:
        raise ValueError("Invalid parameter tolerance")

    def read(path):
        rows = {}
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            for k in (*REQUIRED, metric):
                if k not in r:
                    raise ValueError(f"Missing {k}")
            key = (r["group"], r["seed"])
            if key in rows:
                raise ValueError("Aggregate each group and seed once before comparison")
            rows[key] = r
        if len({r["cell_id"] for r in rows.values()}) != 1:
            raise ValueError("Expected one cell per file")
        return rows

    a, b = read(first), read(second)
    if not a or a.keys() != b.keys():
        raise ValueError("Paired groups/seeds differ")
    groups = {}
    for key, row in a.items():
        other = b[key]
        if any(row[k] != other[k] for k in MATCH):
            raise ValueError("Mismatched split, frames, seed or budget")
        counts = [row["parameter_count"], other["parameter_count"]]
        if min(counts) <= 0 or max(counts) / min(counts) > 1 + parameter_tolerance:
            raise ValueError("Parameter counts outside tolerance")
        difference = other[metric] - row[metric]
        if not np.isfinite(difference):
            raise ValueError("Nonfinite metric")
        groups.setdefault(key[0], []).append(difference)
    values = [np.mean(x) for x in groups.values()]
    rng = np.random.default_rng(2026)
    boot = [np.mean(rng.choice(values, len(values))) for _ in range(2000)]
    return {
        "metric": metric,
        "groups": len(values),
        "paired_delta": float(np.mean(values)),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist() if len(values) > 1 else None,
    }


def score_archive(path):
    """Score submitted predictions only, with no fitted inverse model."""
    with np.load(path, allow_pickle=False) as z:
        truth = z["seq_target"]
        unknown = ~z["seq_known_mask"]
        probs = z["sequence_posterior"]
        if (
            truth.ndim != 1
            or truth.dtype.kind not in "iu"
            or unknown.dtype != bool
            or unknown.shape != truth.shape
            or probs.shape != (len(truth), 20)
            or np.any((truth < 0) | (truth >= 20))
            or not np.isfinite(probs).all()
            or np.any(probs < 0)
            or not np.allclose(probs.sum(1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid fixed prediction archive")
        if not unknown.any():
            return {"unknown_residues": 0, "nll": None, "brier": None, "recovery": None}
        p = probs[unknown]
        y = truth[unknown]
        return {
            "unknown_residues": len(y),
            "nll": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean()),
            "brier": float(np.square(p - np.eye(20)[y]).sum(-1).mean()),
            "recovery": float(np.mean(p.argmax(1) == y)),
        }
