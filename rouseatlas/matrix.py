"""Generate experimental cells lazily. Protocol rows cannot launch a different model by accident."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import product

DEPTHS = ((12, 1),) + tuple(product((2, 3), (2, 4, 6, 8)))
MIXERS = ("rope", "conv", "mamba2")
PRIORS = ("white", "rouse", "screened")
OBS = (("none", 0), ("single", 1), ("repeat64", 64)) + tuple(
    product(("distance", "rbf", "disk", "cov"), (1, 4, 8, 16, 64))
)
CONTEXTS = (
    "endpoints",
    "domain_sequence",
    "domain_ca",
    "domain_surface",
    "mismatched_pose",
    "sparse_hint",
)


@dataclass(frozen=True)
class Cell:
    task: int = 1
    topology: str = "C"
    level: str = "cov"
    kobs: int = 8
    core: int = 2
    loops: int = 2
    mixer: str = "rope"
    sequence: str = "fixed"
    physics: bool = True
    prior: str = "screened"
    context: str = "free"
    backbone: bool = False

    def record(self):
        data = asdict(self)
        key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
        return dict(
            id=key, execution="forward" if self.task == 1 else "protocol", **data
        )


def full(task):
    groups = ("A", "B+", "C") if task == 1 else ("A", "B", "B+", "C")
    for topology in groups:
        dimensions = (
            OBS[:1] if topology == "A" else OBS[1:],
            DEPTHS,
            MIXERS,
            ("fixed",) if task == 1 else ("AR", "MDLM", "BFN"),
            (False, True),
            PRIORS,
            CONTEXTS if task == 3 else ("free",),
            (False, True) if task == 3 else (False,),
        )
        for obs, depth, mixer, seq, physics, prior, context, bb in product(*dimensions):
            yield Cell(
                task, topology, *obs, *depth, mixer, seq, physics, prior, context, bb
            )


def controlled(task):
    base = Cell(
        task=task,
        sequence="fixed" if task == 1 else "BFN",
        context="domain_ca" if task == 3 else "free",
    )
    yield base
    yield replace(base, topology="A", level="none", kobs=0)
    yield replace(base, topology="B+")
    if task != 1:
        yield replace(base, topology="B")
    for level, k in OBS[1:]:
        yield replace(base, level=level, kobs=k)
    for depth, mixer in product(DEPTHS, MIXERS):
        yield replace(base, core=depth[0], loops=depth[1], mixer=mixer)
    for seq, physics in product(
        ("fixed",) if task == 1 else ("BFN", "AR", "MDLM"), (False, True)
    ):
        yield replace(base, sequence=seq, physics=physics)
    for prior in PRIORS:
        yield replace(base, prior=prior)
    if task == 3:
        for ctx, bb in product(CONTEXTS, (False, True)):
            yield replace(base, context=ctx, backbone=bb)


def cells(task, suite):
    if suite == "full":
        yield from full(task)
    else:
        yield from dict.fromkeys(controlled(task))
