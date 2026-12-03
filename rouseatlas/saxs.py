"""C-alpha Debye forward approximation and weighted SAXS curve fit."""

import argparse
import json

import numpy as np


def debye(ca, q, weights=None, form_factors=None):
    """Return ensemble-averaged I(q), with coordinates in Å and q in Å⁻¹."""
    ca = np.asarray(ca, dtype=float)
    q = np.asarray(q, dtype=float)
    if (
        ca.ndim != 3
        or ca.shape[-1] != 3
        or not all(ca.shape[:2])
        or not np.isfinite(ca).all()
    ):
        raise ValueError("Expected finite C-alpha ensemble [frames,residues,3]")
    if q.ndim != 1 or not len(q) or not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("Expected finite nonnegative q values")
    nframes, length, _ = ca.shape
    weights = np.ones(nframes) if weights is None else np.asarray(weights, dtype=float)
    factors = (
        np.ones(length)
        if form_factors is None
        else np.asarray(form_factors, dtype=float)
    )
    if (
        weights.shape != (nframes,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not weights.sum() > 0
    ):
        raise ValueError("Invalid ensemble weights")
    if factors.shape == (length,):
        factors = np.broadcast_to(factors, (len(q), length))
    if factors.shape != (len(q), length) or not np.isfinite(factors).all():
        raise ValueError("Invalid bead form factors")
    i, j = np.triu_indices(length, k=1)
    curve = np.square(factors).sum(axis=1)
    for start in range(0, len(i), 4096):
        left, right = i[start : start + 4096], j[start : start + 4096]
        contribution = np.zeros(len(q))
        for first in range(0, nframes, 16):
            last = min(nframes, first + 16)
            d = np.linalg.norm(ca[first:last, left] - ca[first:last, right], axis=-1)
            for qfirst in range(0, len(q), 32):
                sl = slice(qfirst, qfirst + 32)
                sinc = np.sinc(q[sl, None, None] * d[None] / np.pi)
                pair = factors[sl, left] * factors[sl, right]
                contribution[sl] += np.einsum(
                    "qfp,qp,f->q", sinc, pair, weights[first:last], optimize=True
                )
        curve += 2 * contribution / weights.sum()
    return curve


def fit_curve(prediction, intensity, sigma, background=True):
    prediction, intensity, sigma = map(
        lambda x: np.asarray(x, dtype=float), (prediction, intensity, sigma)
    )
    n = len(prediction)
    params = 2 if background else 1
    if (
        prediction.shape != (n,)
        or intensity.shape != (n,)
        or sigma.shape != (n,)
        or n <= params
        or not all(np.isfinite(x).all() for x in (prediction, intensity, sigma))
        or np.any(sigma <= 0)
    ):
        raise ValueError("Invalid SAXS intensities or uncertainties")
    design = (
        np.column_stack((prediction, np.ones(n))) if background else prediction[:, None]
    )
    coeff, _, rank, _ = np.linalg.lstsq(
        design / sigma[:, None], intensity / sigma, rcond=None
    )
    if rank != params or coeff[0] <= 0:
        raise ValueError("Unidentifiable fit or nonpositive intensity scale")
    reduced_chi2 = float(
        np.square((design @ coeff - intensity) / sigma).sum() / (n - params)
    )
    return dict(
        scale=float(coeff[0]),
        background=float(coeff[1]) if background else 0.0,
        reduced_chi2=reduced_chi2,
        points=n,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "ensemble",
        help="RouseAtlas prediction archive (ca_pred) or coordinate archive (ca), in Å",
    )
    p.add_argument("curve", help="Three-column q, intensity, uncertainty table")
    p.add_argument("--q-unit", required=True, choices=("angstrom^-1", "nm^-1"))
    p.add_argument("--no-background", action="store_true")
    p.add_argument("--out", help="Optional table with experimental and predicted curves")
    args = p.parse_args()
    q, intensity, sigma = np.loadtxt(args.curve, ndmin=2).T
    q = q / 10 if args.q_unit == "nm^-1" else q
    with np.load(args.ensemble, allow_pickle=False) as data:
        if "ca_pred" in data:
            prediction = debye(data["ca_pred"], q)
        else:
            prediction = debye(data["ca"], q, data.get("weights"))
    result = fit_curve(prediction, intensity, sigma, not args.no_background)
    if args.out:
        fitted = result["scale"] * prediction + result["background"]
        np.savetxt(
            args.out,
            np.column_stack((q, intensity, sigma, prediction, fitted)),
            header="q_A^-1 I_exp sigma I_Debye I_fitted",
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
