"""Resolve the audited V4.5 experiment routes and long-chain expansion variants."""

import csv
import hashlib
import json
from pathlib import Path


TABLES = {
    "controlled": "controlled_data_alignment.tsv",
    "controlled-40pct": "controlled_40pct_alignment.tsv",
    "s01-longchain": "s01_longchain_alignment.tsv",
    "atlas-k4": "atlas_k4_alignment.tsv",
    "alphaflex-static": "alphaflex_static_controls.tsv",
    "alphaflex-mobile": "alphaflex_mobile_alignment.tsv",
}


def release_root(path):
    path = Path(path).resolve()
    return next(
        (parent for parent in path.parents if parent.name == "ROUSEATLAS_V45"), None
    )


def release_routes(root, variant):
    root = Path(root).resolve()
    if root.name != "ROUSEATLAS_V45":
        raise ValueError("Pass the ROUSEATLAS_V45 release root")
    audit = root / "audit_and_tools"
    sealed = dict(
        json.loads((audit / "controlled_data_audit.json").read_text())[
            "manifest_sha256"
        ]
    )
    for extra_name in ("longchain_enrollment_audit.json", "partition_40pct_audit.json"):
        extra_audit = audit / extra_name
        if extra_audit.exists():
            sealed.update(
                json.loads(extra_audit.read_text()).get("manifest_sha256", {})
            )
    with (audit / TABLES[variant]).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    routes, verified = {}, set()
    for row in rows:
        relative = row["manifest"]
        manifest = (root / relative).resolve()
        if relative not in sealed or not manifest.is_relative_to(root):
            raise ValueError(f"Route is outside the audited release: {relative}")
        if (
            manifest not in verified
            and hashlib.sha256(manifest.read_bytes()).hexdigest() != sealed[relative]
        ):
            raise ValueError(f"Manifest failed its release checksum: {relative}")
        verified.add(manifest)
        key = row["id"]
        if key in routes or row["checkpoint_selection"] not in {
            "final_step",
            "validation",
        }:
            raise ValueError(f"Invalid release route for {key}")
        routes[key] = (
            manifest,
            int(row["effective_kobs"]),
            row["checkpoint_selection"] == "final_step",
        )
    return routes
