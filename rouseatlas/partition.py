"""Zero-waste 40% homology clustering, 4D biophysical stratification, and frequency balancing."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


SPLIT_RATIOS = {"train": 0.85, "valid": 0.075, "test": 0.075}
MODALITY_TARGETS = {"cg": 0.50, "domain": 0.30, "allatom": 0.20}


def length_band(length):
    if length < 50:
        return "L_short"
    if length < 100:
        return "L_med"
    if length < 200:
        return "L_long"
    return "L_ultra"


def classify_polymer_phase(seq):
    """Das-Pappu charge phase + aromatic sticker classification for an amino-acid string."""
    n = max(1, len(seq))
    pos = (seq.count("K") + seq.count("R")) / n
    neg = (seq.count("D") + seq.count("E")) / n
    fcr = pos + neg
    ncpr = abs(pos - neg)
    arom = (seq.count("F") + seq.count("Y") + seq.count("W")) / n
    if fcr < 0.25:
        return "R1_sticker_prion" if arom >= 0.08 else "R1_weak_polar"
    if fcr <= 0.35:
        return "R2_janus"
    if ncpr <= 0.35:
        return "R3_polyampholyte"
    return "R45_polyelectrolyte"


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        p = self.parent.setdefault(x, x)
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        return p

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def open_maybe_gz(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open("r")


def partition_records(
    records,
    edges_iter=(),
    wetlab_seq_hashes=frozenset(),
    pinned_test_ids=frozenset(),
    identity_cutoff=40.0,
    strict_eval_cutoff=30.0,
    max_evalue=1e-3,
    ratios=SPLIT_RATIOS,
):
    """
    Partition records into train / valid / test with ZERO data waste:
      1. Build connected components using parent_accession, exact sequence_sha256,
         and homology edges (identity >= identity_cutoff, evalue <= max_evalue).
      2. Reserve ONLY clusters hitting actual wet-lab holdouts (PED / verified IDR SAXS).
      3. Pin clusters containing precomputed replicate test IDs into 'test'.
      4. Assign remaining whole clusters greedily to match target ratios both within
         each 4D stratum (modality, topology, length_band, polymer_phase) and globally.
      5. Annotate each 'test' record with lt30_to_train using edges >= strict_eval_cutoff.
    """
    uf = UnionFind()
    seq_to_node = {}
    parent_to_node = {}

    for rec in records:
        sha = rec["sequence_sha256"]
        uf.find(sha)
        seq_to_node[sha] = sha
        p_acc = rec.get("parent_accession")
        if p_acc:
            prev = parent_to_node.setdefault(p_acc, sha)
            uf.union(prev, sha)

    strict_neighbors = defaultdict(set)
    wetlab_hit_nodes = set(wetlab_seq_hashes)

    for q_sha, t_sha, ident, aln_len, qcov, tcov, evalue in edges_iter:
        if aln_len < 20 or max(qcov, tcov) < 0.8:
            continue
        # Protect wet-lab targets even at strict_eval_cutoff (30%).
        if ident >= strict_eval_cutoff and evalue <= 1e-2:
            if q_sha in wetlab_seq_hashes and t_sha in seq_to_node:
                wetlab_hit_nodes.add(t_sha)
            if t_sha in wetlab_seq_hashes and q_sha in seq_to_node:
                wetlab_hit_nodes.add(q_sha)
            if q_sha in seq_to_node and t_sha in seq_to_node:
                strict_neighbors[q_sha].add(t_sha)
                strict_neighbors[t_sha].add(q_sha)
        # Merge homology clusters at standard 40% cutoff & evalue <= 1e-3.
        if (
            ident >= identity_cutoff
            and evalue <= max_evalue
            and q_sha in seq_to_node
            and t_sha in seq_to_node
        ):
            uf.union(q_sha, t_sha)

    clusters = defaultdict(list)
    for rec in records:
        root = uf.find(rec["sequence_sha256"])
        clusters[root].append(rec)

    wetlab_roots = {uf.find(s) for s in wetlab_hit_nodes if s in uf.parent}
    pinned_test_roots = {
        uf.find(rec["sequence_sha256"])
        for rec in records
        if rec["record_id"] in pinned_test_ids
    } - wetlab_roots

    # Canonical deterministic cluster IDs.
    root_to_gid = {
        root: "fam_" + hashlib.sha256(root.encode()).hexdigest()[:16]
        for root in sorted(clusters)
    }

    split_assignment = {}
    for root in wetlab_roots:
        split_assignment[root] = "wetlab_reserved"
    for root in pinned_test_roots:
        split_assignment[root] = "test"

    # Track counts globally and per 4D stratum for active splits.
    splits = ("train", "valid", "test")
    global_counts = Counter()
    stratum_counts = defaultdict(Counter)

    def rec_stratum(r):
        seq = r.get("idr_sequence") or r["sequence"]
        return (
            r.get("modality", "cg"),
            r.get("topology", "free_idr"),
            length_band(len(seq)),
            classify_polymer_phase(seq),
        )

    for root in pinned_test_roots:
        for r in clusters[root]:
            global_counts["test"] += 1
            stratum_counts[rec_stratum(r)]["test"] += 1

    # Group unassigned clusters by their dominant 4D stratum, largest cluster first.
    pending_by_stratum = defaultdict(list)
    for root, members in clusters.items():
        if root in split_assignment:
            continue
        dom_stratum = Counter(rec_stratum(m) for m in members).most_common(1)[0][0]
        pending_by_stratum[dom_stratum].append((root, members))

    for st_key in sorted(pending_by_stratum):
        group_list = sorted(
            pending_by_stratum[st_key],
            key=lambda kv: (-len(kv[1]), root_to_gid[kv[0]]),
        )
        for root, members in group_list:
            s_tot = sum(stratum_counts[st_key].values()) + len(members)
            g_tot = sum(global_counts.values()) + len(members)

            def deficit_score(sp):
                s_def = ratios[sp] - (stratum_counts[st_key][sp] / max(1, s_tot))
                g_def = ratios[sp] - (global_counts[sp] / max(1, g_tot))
                return 0.75 * s_def + 0.25 * g_def

            chosen = max(splits, key=deficit_score)
            split_assignment[root] = chosen
            for m in members:
                global_counts[chosen] += 1
                stratum_counts[rec_stratum(m)][chosen] += 1

    train_shas = {
        r["sequence_sha256"]
        for root, members in clusters.items()
        if split_assignment[root] == "train"
        for r in members
    }

    output = []
    for root in sorted(clusters, key=lambda k: root_to_gid[k]):
        sp = split_assignment[root]
        gid = root_to_gid[root]
        for r in clusters[root]:
            sha = r["sequence_sha256"]
            st = rec_stratum(r)
            item = {
                **r,
                "group": gid,
                "split": sp,
                "stratum": "|".join(st),
            }
            if sp == "test":
                item["lt30_to_train"] = not bool(strict_neighbors[sha] & train_shas)
            output.append(item)
    return output


def compute_sample_weights(
    train_rows,
    modality_targets=MODALITY_TARGETS,
):
    """
    Compute balanced positive sample_weight for each training row:
      w_i ∝ (1 / sqrt(|group|)) * topo_boost * phase_boost * length_boost,
    then renormalize each modality bucket so total sampling mass matches modality_targets.
    """
    if not train_rows:
        return []
    grp_counts = Counter(r["group"] for r in train_rows)
    phase_counts = Counter(r.get("polymer_phase", "R1_weak_polar") for r in train_rows)
    median_phase = sorted(phase_counts.values())[len(phase_counts) // 2]

    raw = []
    modalities = []
    for r in train_rows:
        g_factor = 1.0 / math.sqrt(max(1, grp_counts[r["group"]]))
        topo = r.get("topology", "free_idr")
        topo_factor = 1.5 if topo == "two_domain_linker" else 1.0
        ph = r.get("polymer_phase", "R1_weak_polar")
        ph_factor = min(2.0, max(0.7, math.sqrt(median_phase / max(1, phase_counts[ph]))))
        seq_len = int(r.get("length", 80))
        len_factor = min(2.0, max(0.75, math.sqrt(seq_len / 80.0)))
        mod = r.get("modality", "cg")
        modalities.append(mod)
        raw.append(g_factor * topo_factor * ph_factor * len_factor)

    present_mods = sorted(set(modalities))
    active_target_sum = sum(modality_targets.get(m, 0.1) for m in present_mods)
    mod_sums = Counter()
    for m, w in zip(modalities, raw):
        mod_sums[m] += w

    scaled = []
    for m, w in zip(modalities, raw):
        target_share = modality_targets.get(m, 0.1) / max(1e-12, active_target_sum)
        scaled.append(w * target_share / max(1e-12, mod_sums[m]))

    mean_w = sum(scaled) / len(scaled)
    return [round(w / max(1e-12, mean_w), 6) for w in scaled]


def read_edges_tsv(path):
    with open_maybe_gz(path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            yield (
                row["query_sha256"],
                row["target_sha256"],
                float(row["identity_percent"]),
                int(float(row["alignment_length"])),
                float(row["query_coverage"]),
                float(row["target_coverage"]),
                float(row["evalue"]),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", required=True, type=Path, help="Input candidate JSONL")
    p.add_argument("--edges", required=True, type=Path, help="MMseqs2 TSV / TSV.GZ edge table")
    p.add_argument("--wetlab-hashes", type=Path, help="Optional newline-separated wetlab sequence SHA256s")
    p.add_argument("--pinned-test-ids", type=Path, help="Optional newline-separated record_ids pinned to test")
    p.add_argument("--identity", type=float, default=40.0)
    p.add_argument("--max-evalue", type=float, default=1e-3)
    p.add_argument("--out", required=True, type=Path, help="Output partitioned JSONL")
    p.add_argument("--audit-out", required=True, type=Path, help="Output summary audit JSON")
    args = p.parse_args()

    with open_maybe_gz(args.candidates) as stream:
        recs = [json.loads(line) for line in stream]
    wet = (
        frozenset(args.wetlab_hashes.read_text().split())
        if args.wetlab_hashes and args.wetlab_hashes.exists()
        else frozenset()
    )
    pinned = (
        frozenset(args.pinned_test_ids.read_text().split())
        if args.pinned_test_ids and args.pinned_test_ids.exists()
        else frozenset()
    )

    assigned = partition_records(
        recs,
        edges_iter=read_edges_tsv(args.edges),
        wetlab_seq_hashes=wet,
        pinned_test_ids=pinned,
        identity_cutoff=args.identity,
        max_evalue=args.max_evalue,
    )
    train_subset = [r for r in assigned if r["split"] == "train"]
    for r in train_subset:
        seq = r.get("idr_sequence") or r["sequence"]
        r["length"] = len(seq)
        r["polymer_phase"] = classify_polymer_phase(seq)
    weights = compute_sample_weights(train_subset)
    for r, w in zip(train_subset, weights):
        r["sample_weight"] = w

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out_f:
        for r in assigned:
            print(json.dumps(r), file=out_f)

    by_split = Counter(r["split"] for r in assigned)
    by_mod_split = Counter((r.get("modality", "cg"), r["split"]) for r in assigned)
    test_rows = [r for r in assigned if r["split"] == "test"]
    lt30_cnt = sum(1 for r in test_rows if r.get("lt30_to_train"))
    summary = {
        "identity_cutoff_percent": args.identity,
        "max_evalue": args.max_evalue,
        "total_input_records": len(recs),
        "splits": dict(by_split),
        "by_modality_and_split": {f"{m}/{s}": c for (m, s), c in sorted(by_mod_split.items())},
        "unique_groups_by_split": {
            sp: len({r["group"] for r in assigned if r["split"] == sp})
            for sp in sorted(by_split)
        },
        "test_lt30_subset_count": lt30_cnt,
        "test_lt30_fraction": round(lt30_cnt / max(1, len(test_rows)), 4),
    }
    args.audit_out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
