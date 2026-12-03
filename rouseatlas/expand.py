"""Enroll the 1,912 screened S01 long chains and convert S08 all-atom trajectories."""

import argparse
import csv
import hashlib
import json
import math
import struct
import tempfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from .matrix import cells
from .model import ALPHABET
from .partition import compute_sample_weights


def integrated_tau(series):
    """Automatic windowing integrated autocorrelation time (in frames)."""
    x = np.asarray(series, dtype=np.float64) - np.mean(series, dtype=np.float64)
    var = float(np.dot(x, x) / len(x))
    if var <= 1e-12:
        return 0.5
    fft = np.fft.rfft(x, n=2 * len(x))
    acf = np.fft.irfft(fft * np.conj(fft))[: len(x)] / (var * np.arange(len(x), 0, -1))
    tau = 0.5
    for lag in range(1, len(x) // 2):
        if acf[lag] <= 0.0:
            break
        tau += float(acf[lag])
        if lag >= 5.0 * tau:
            break
    return max(0.5, tau)


def compute_blocks(xyz_angstrom):
    """Build two bidirectional 3-role frame splits from 990 equilibrated frames [10..1000]."""
    eq = xyz_angstrom[10:1000]
    centered = eq - eq.mean(axis=1, keepdims=True)
    rg = np.sqrt(np.square(centered).sum(axis=-1).mean(axis=-1))
    ree = np.linalg.norm(eq[:, 0] - eq[:, -1], axis=-1)
    tau = max(integrated_tau(rg), integrated_tau(ree))
    guard = max(2, min(28, int(math.ceil(4.5 * tau))))
    stride = max(1, min(14, int(math.ceil(2.0 * tau))))
    mid = 10 + (990 - guard) // 2
    b_left = (10, mid)
    b_right = (mid + guard, 1000)
    layouts = []
    for obs_range, tgt_range in ((b_left, b_right), (b_right, b_left)):
        candidates = np.arange(obs_range[0], obs_range[1], stride, dtype=np.int64)
        if len(candidates) > 64:
            candidates = candidates[np.linspace(0, len(candidates) - 1, 64, dtype=int)]
        t_mid = (tgt_range[0] + tgt_range[1]) // 2
        g_left = stride // 2
        g_right = stride - g_left
        slots = np.arange(tgt_range[0], t_mid - g_left, stride, dtype=np.int64)
        stats = np.arange(t_mid + g_right, tgt_range[1], stride, dtype=np.int64)
        layouts.append((candidates, slots, stats))
    ess = float(990.0 / max(1.0, 2.0 * tau))
    return layouts, tau, ess


def read_xtc_member(archive, member, expected_len):
    from mdtraj.formats import XTCTrajectoryFile

    info = archive.getinfo(member)
    with open(archive.filename, "rb") as raw:
        raw.seek(info.header_offset)
        header = raw.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid ZIP member header")
        raw.seek(sum(struct.unpack_from("<HH", header, 26)), 1)
        data = raw.read(info.compress_size)
    if info.compress_type == ZIP_DEFLATED:
        dec = zlib.decompressobj(-15)
        data = dec.decompress(data, info.file_size + 1)
    elif info.compress_type != ZIP_STORED:
        raise ValueError("Unsupported ZIP compression")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"CRC mismatch on {member}")
    with tempfile.NamedTemporaryFile(suffix=".xtc") as tmp:
        tmp.write(data)
        tmp.flush()
        with XTCTrajectoryFile(tmp.name) as src:
            xyz = src.read()[0]
    if xyz.shape != (1000, expected_len, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Unexpected trajectory shape {xyz.shape} for {member}")
    return xyz * np.float32(10.0)


def write_s01_npz(path, seq_str, xyz, blocks, **extra):
    seq = np.array([ALPHABET.index(aa) for aa in seq_str], dtype=np.int64)
    idx = np.concatenate(blocks)
    roles = np.repeat(np.arange(3, dtype=np.int64), [len(b) for b in blocks])
    payload = dict(
        seq_target=seq,
        region_id=np.zeros(len(seq), dtype=np.int64),
        seq_known_mask=np.ones(len(seq), dtype=bool),
        source_ff_id=np.array(0),
        ca=xyz[idx].astype(np.float32),
        ca_mask=np.ones((len(idx), len(seq)), dtype=bool),
        weights=np.ones(len(idx), dtype=np.float32),
        role=roles,
        block=roles.copy(),
        frame_id=idx.astype(np.int64),
        **extra,
    )
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)


def enroll_longchain(args):
    root = Path(args.release_root).resolve()
    if root.name != "ROUSEATLAS_V45":
        raise ValueError("--release-root must point to ROUSEATLAS_V45")
    roster_tsv = Path(__file__).resolve().parents[1] / "experiments/longchain_1912.tsv"
    with roster_tsv.open() as f:
        wanted = {r["record_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    excl_path = root / "wetlab_priority/excluded_groups.txt"
    excl_groups = set(excl_path.read_text().split()) if excl_path.exists() else set()

    lineage = {}
    with Path(args.lineage).open() as stream:
        for line in stream:
            row = json.loads(line)
            rid = row.get("record_id")
            if rid in wanted and row.get("source") == "S01":
                ref = row["native"]["coordinate_ref"]
                member = ref.split("!/", 1)[1] if "!/" in ref else ref
                lineage[rid] = (
                    row["sequence"],
                    row["exact_parent_group"],
                    member,
                )
    if len(lineage) != len(wanted):
        raise ValueError(
            f"Matched {len(lineage)}/{len(wanted)} long-chain records in lineage"
        )

    s01_dir = root / "s01_task1_task2"
    out_samples = s01_dir / "samples_longchain"
    out_samples.mkdir(parents=True, exist_ok=True)
    base_rows = list(csv.DictReader((s01_dir / "manifest.csv").open()))
    existing_groups_non_train = {
        r["group"] for r in base_rows if r["split"] != "train"
    }

    items = [
        (rid, *lineage[rid])
        for rid in sorted(wanted)
        if lineage[rid][1] not in excl_groups
        and lineage[rid][1] not in existing_groups_non_train
    ]

    with ZipFile(args.idrome_zip) as archive:

        def convert_one(item):
            rid, seq_str, grp, member = item
            names = [f"samples_longchain/{rid}_d0.npz", f"samples_longchain/{rid}_d1.npz"]
            xyz = read_xtc_member(archive, member, len(seq_str))
            layouts, tau, ess = compute_blocks(xyz)
            kept = []
            for name, blocks in zip(names, layouts):
                if len(blocks[0]) < 64 or len(blocks[1]) < 1 or len(blocks[2]) < 2:
                    continue
                target = s01_dir / name
                if not target.exists():
                    write_s01_npz(
                        target,
                        seq_str,
                        xyz,
                        blocks,
                        tau_int_frames=np.array(tau),
                        ess=np.array(ess),
                        source_method=np.array("S01_CALVADOS2_LONGCHAIN"),
                    )
                kept.append({"path": name, "group": grp, "split": "train"})
            return kept

        added = []
        with ThreadPoolExecutor(args.workers) as pool:
            for idx, rows in enumerate(pool.map(convert_one, items), 1):
                added.extend(rows)
                if idx % 200 == 0:
                    print(f"Enrolled {idx}/{len(items)} long-chain constructs", flush=True)

    merged = base_rows + added
    manifest_out = s01_dir / "manifest_longchain.csv"
    with manifest_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "group", "split"], lineterminator="\n")
        w.writeheader()
        w.writerows(merged)

    rel_manifest = "s01_task1_task2/manifest_longchain.csv"
    digest = hashlib.sha256(manifest_out.read_bytes()).hexdigest()
    audit_dir = root / "audit_and_tools"
    aln_out = audit_dir / "s01_longchain_alignment.tsv"
    with aln_out.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "task", "manifest", "effective_kobs", "checkpoint_selection"],
            delimiter="\t",
            lineterminator="\n",
        )
        w.writeheader()
        for t in (1, 2):
            for c in cells(t, "controlled"):
                rec = c.record()
                w.writerow(
                    {
                        "id": rec["id"],
                        "task": t,
                        "manifest": rel_manifest,
                        "effective_kobs": c.kobs,
                        "checkpoint_selection": "validation",
                    }
                )
    audit_payload = {
        "enrolled_constructs": len(items),
        "added_directional_samples": len(added),
        "total_samples": len(merged),
        "manifest_sha256": {rel_manifest: digest},
    }
    (audit_dir / "longchain_enrollment_audit.json").write_text(
        json.dumps(audit_payload, indent=2)
    )
    print(json.dumps(audit_payload))


def convert_bioemu_allatom(args):
    """Extract authentic explicit-solvent 4-atom (N, CA, C, O) trajectories from S08 BioEmu archives."""
    import mdtraj as md

    out = Path(args.out).resolve()
    (out / "samples").mkdir(parents=True, exist_ok=True)
    protected_seqs = set()
    if args.release_root is not None:
        saxs_m = Path(args.release_root) / "wetlab_priority/saxs_annotations.jsonl"
        if saxs_m.exists():
            for line in saxs_m.read_text().splitlines():
                row = json.loads(line)
                if "sequence" in row:
                    protected_seqs.add(row["sequence"])
    manifest_rows = []
    with tempfile.TemporaryDirectory() as tmp, ZipFile(args.zip) as zf:
        topos = [m for m in zf.namelist() if m.endswith("/topology.pdb")]
        if args.limit:
            topos = topos[: args.limit]
        for idx, topo_member in enumerate(topos):
            prefix = topo_member.rsplit("/", 1)[0]
            sys_name = Path(prefix).name
            xtcs = sorted(
                m
                for m in zf.namelist()
                if m.startswith(prefix + "/trajs/") and m.endswith(".xtc")
            )
            if not xtcs:
                continue
            topo_path = Path(tmp) / f"{idx}_top.pdb"
            topo_path.write_bytes(zf.read(topo_member))
            frames_list = []
            seq_chars = None
            for xtc_m in xtcs[:3]:
                xtc_path = Path(tmp) / f"{idx}_{Path(xtc_m).name}"
                xtc_path.write_bytes(zf.read(xtc_m))
                traj = md.load(str(xtc_path), top=str(topo_path))
                residues = list(traj.topology.residues)
                if any(r.code not in ALPHABET for r in residues) or len(residues) < 8:
                    frames_list = []
                    break
                seq_chars = "".join(r.code for r in residues)
                if seq_chars in protected_seqs:
                    frames_list = []
                    break
                atom_idx = []
                ok = True
                for r in residues:
                    by_name = {a.name: a.index for a in r.atoms}
                    o_idx = by_name.get("O", by_name.get("OXT", by_name.get("OT1")))
                    if not all(k in by_name for k in ("N", "CA", "C")) or o_idx is None:
                        ok = False
                        break
                    atom_idx.append([by_name["N"], by_name["CA"], by_name["C"], o_idx])
                if not ok:
                    frames_list = []
                    break
                bb = traj.xyz[:, np.array(atom_idx)] * np.float32(10.0)
                if np.isfinite(bb).all() and len(bb) >= 24:
                    frames_list.append(bb)
                xtc_path.unlink(missing_ok=True)
            topo_path.unlink(missing_ok=True)
            if not frames_list or seq_chars is None:
                continue
            bb_all = np.concatenate(frames_list, axis=0)
            if len(bb_all) < 24:
                continue
            # Partition into 3 disjoint blocks (obs, slot, stats) and assign split by hash.
            n_tot = len(bb_all)
            c_end = min(64, n_tot // 2)
            rem = n_tot - c_end
            s_end = c_end + max(1, rem // 2)
            blocks = (
                np.arange(0, c_end),
                np.arange(c_end, s_end),
                np.arange(s_end, n_tot),
            )
            if len(blocks[2]) < 2:
                continue
            digest = hashlib.sha256(seq_chars.encode()).hexdigest()
            bucket = int(digest[:4], 16) % 10
            split = "train" if bucket < 8 else ("valid" if bucket == 8 else "test")
            rel_name = f"samples/{sys_name}.npz"
            write_s01_npz(
                out / rel_name,
                seq_chars,
                bb_all[:, :, 1],
                blocks,
                source_ff_id=np.array(2),
                bb_ncaco=bb_all[np.concatenate(blocks)],
                has_real_bb=np.array(True),
                backmapped=np.array(False),
                source_method=np.array("S08_BIOEMU_ALLATOM"),
            )
            manifest_rows.append(
                {"path": rel_name, "group": digest[:16], "split": split}
            )
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "group", "split"], lineterminator="\n")
        w.writeheader()
        w.writerows(manifest_rows)
    print(json.dumps({"converted_systems": len(manifest_rows), "out": str(out)}))


def build_unified_manifest(args):
    """Merge S01 (+1,912 long chains if enrolled), AlphaFlex, and ATLAS into one master manifest.csv."""
    root = Path(args.release_root).resolve()
    if root.name != "ROUSEATLAS_V45":
        raise ValueError("--release-root must point to ROUSEATLAS_V45")
    s01_40 = root / "s01_task1_task2/manifest_40pct.csv"
    s01_lc = root / "s01_task1_task2/manifest_longchain.csv"
    s01_src = (
        s01_40
        if s01_40.exists()
        else (s01_lc if s01_lc.exists() else (root / "s01_task1_task2/manifest_all.csv"))
    )
    af_40 = root / "task3_alphaflex/manifest_40pct.csv"
    af_src = af_40 if af_40.exists() else (root / "task3_alphaflex/manifest_all.csv")
    sources = [
        ("cg", s01_src),
        ("domain", af_src),
        ("allatom", root / "task3_atlas_replicate_roles/manifest_k1.csv"),
    ]
    s08_m = root / "allatom_bioemu_s08/manifest.csv"
    if s08_m.exists():
        sources.append(("allatom", s08_m))
    for extra in args.extra_manifest or []:
        sources.append(("allatom", Path(extra).resolve()))

    merged = []
    seen_paths = set()
    group_splits = {}
    for mod_tag, src in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing component manifest: {src}")
        with src.open() as stream:
            for row in csv.DictReader(stream):
                abs_sample = (src.parent / row["path"]).resolve()
                rel_to_root = str(abs_sample.relative_to(root))
                if rel_to_root in seen_paths:
                    continue
                seen_paths.add(rel_to_root)
                grp, sp = row["group"], row["split"]
                if group_splits.setdefault(grp, sp) != sp:
                    raise ValueError(f"Cross-split homology conflict on group {grp}")
                merged.append(
                    {
                        "path": rel_to_root,
                        "group": grp,
                        "split": sp,
                        "modality": row.get("modality", mod_tag),
                        "topology": row.get("topology", "free_idr" if mod_tag == "cg" else "domain_idr"),
                        "polymer_phase": row.get("polymer_phase", "R1_weak_polar"),
                        "length": int(row["length"]) if row.get("length") else 80,
                    }
                )

    train_items = [r for r in merged if r["split"] == "train"]
    weights = compute_sample_weights(train_items)
    for r, w in zip(train_items, weights):
        r["sample_weight"] = w
    for r in merged:
        if r["split"] != "train":
            r["sample_weight"] = 1.0

    out_csv = root / "manifest_unified.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["path", "group", "split", "sample_weight", "modality"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(merged)
    by_split = {
        sp: sum(1 for r in merged if r["split"] == sp)
        for sp in ("train", "valid", "test")
    }
    mod_mass = Counter()
    tot_w = sum(r["sample_weight"] for r in train_items) or 1.0
    for r in train_items:
        mod_mass[r["modality"]] += r["sample_weight"] / tot_w
    print(
        json.dumps(
            {
                "manifest": str(out_csv),
                "total_samples": len(merged),
                "unique_groups": len(group_splits),
                "by_split": by_split,
                "train_sampling_share_by_modality": {k: round(v, 4) for k, v in sorted(mod_mass.items())},
                "included_sources": [
                    str(s.relative_to(root)) if s.is_relative_to(root) else str(s)
                    for _, s in sources
                ],
            }
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    lc = sub.add_parser("longchain")
    lc.add_argument("--release-root", required=True, type=Path)
    lc.add_argument("--lineage", required=True, type=Path)
    lc.add_argument("--idrome-zip", required=True, type=Path)
    lc.add_argument("--workers", type=int, default=8)

    aa = sub.add_parser("bioemu-allatom")
    aa.add_argument("--zip", required=True, type=Path)
    aa.add_argument("--out", required=True, type=Path)
    aa.add_argument("--release-root", type=Path)
    aa.add_argument("--limit", type=int)

    uni = sub.add_parser("unified")
    uni.add_argument("--release-root", required=True, type=Path)
    uni.add_argument("--extra-manifest", nargs="*", type=Path)

    args = p.parse_args()
    if args.cmd == "longchain":
        enroll_longchain(args)
    elif args.cmd == "bioemu-allatom":
        convert_bioemu_allatom(args)
    else:
        build_unified_manifest(args)


if __name__ == "__main__":
    main()
