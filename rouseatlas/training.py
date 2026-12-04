"""Reproducible variable-length microbatches and validation across Tasks 1, 2, and 3."""

import bisect
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .data import load
from .engine import loss


class ChainStream(Dataset):
    def __init__(self, rows, count, seed, task=1, start_index=0, window_size=0, window_overlap=128):
        self.window_size, self.window_overlap = window_size, window_overlap
        self.start_index = start_index
        self.rows, self.count, self.seed, self.task = rows, count, seed, task
        has_explicit = any(isinstance(r.get("sample_weight"), float) for r in rows)
        if has_explicit:
            weights = [float(r.get("sample_weight", 1.0)) for r in rows]
        else:
            grp_counts = Counter(r["group"] for r in rows)
            if max(grp_counts.values(), default=1) > 1:
                weights = [1.0 / math.sqrt(grp_counts[r["group"]]) for r in rows]
            else:
                weights = None
        if weights is not None:
            total = sum(weights)
            acc = 0.0
            self.cum_weights = []
            for w in weights:
                acc += w / total
                self.cum_weights.append(acc)
            self.cum_weights[-1] = 1.0
        else:
            self.cum_weights = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        seed = self.seed + (index + self.start_index) * 1009
        rng = random.Random(seed)
        if self.cum_weights is None:
            row = rng.choice(self.rows)
        else:
            pick = bisect.bisect_left(self.cum_weights, rng.random())
            row = self.rows[min(pick, len(self.rows) - 1)]
        sample = load(row["path"], "cpu", task=self.task)
        if self.window_size:
            from .windows import training_window
            sample = training_window(sample, self.window_size, self.window_overlap, seed, self.task)
        return row["group"], seed, sample


def lr_multiplier(step, total, warmup):
    if step <= warmup:
        return step / max(1, warmup)
    phase = (step - warmup - 1) / max(1, total - warmup - 1)
    return 0.05 + 0.95 * (1 + math.cos(math.pi * phase)) / 2


@torch.no_grad()
def validate(
    model,
    rows,
    kobs,
    slots,
    seed,
    device,
    task=1,
    context_mode="free",
    backbone_stage0=False,
    omni=False,
    plm_cache=None,
):
    model.eval()
    values = []
    try:
        for index, row in enumerate(rows):
            item_seed = seed + index
            torch.manual_seed(item_seed)
            sample = load(row["path"], device, task=0 if omni else task)
            values.append(
                loss(
                    model,
                    sample,
                    kobs,
                    slots,
                    item_seed,
                    context_mode=context_mode,
                    backbone_stage0=backbone_stage0,
                    omni=omni,
                    plm_cache=plm_cache,
                ).item()
            )
    finally:
        model.train()
    result = sum(values) / len(values)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite validation loss")
    return result


def fit(model, train_rows, valid_rows, args, config, save):
    import torch.distributed as dist

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    fixed_steps = getattr(args, "fixed_steps", False)
    backbone_stage0 = getattr(args, "backbone_stage0", False)
    omni = getattr(args, "omni", False)
    plm_cache = getattr(args, "plm_cache", None)
    window_size = getattr(args, "train_window", 0)
    window_overlap = getattr(args, "window_overlap", 128)
    if window_size:
        from .windows import window_starts
        window_starts(window_size + 1, window_size, window_overlap)
        if plm_cache is not None:
            raise ValueError("Training windows require window-specific PLM views; full-chain cache is incompatible")
    if not valid_rows and not fixed_steps:
        raise ValueError("A validation split is required for checkpoint selection")
    task = 0 if omni else config["cell"]["task"]
    context_mode = config["cell"]["context"]
    local_accum = max(1, math.ceil(args.grad_accum / world_size))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    resume_path = Path(args.out) / "latest.pt"
    resumed = None
    start_step = 0
    if getattr(args, "resume", False):
        if not resume_path.is_file():
            raise FileNotFoundError(f"No optimizer checkpoint to resume: {resume_path}")
        resumed = torch.load(resume_path, map_location=args.device, weights_only=True)
        old = resumed["metadata"]
        for key in ("config", "cell", "seed", "steps", "slots", "world_size", "lr"):
            if old[key] != config[key]:
                raise ValueError(f"Resume configuration changed: {key}")
        if old["split_hash"] != hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest():
            raise ValueError("Resume manifest changed")
        if old["grad_accum"] != local_accum * world_size:
            raise ValueError("Resume accumulation changed")
        if old["plm_cache"] != (None if plm_cache is None else str(plm_cache)):
            raise ValueError("Resume PLM cache changed")
        if (old.get("train_window", 0), old.get("window_overlap", 128)) != (window_size, window_overlap):
            raise ValueError("Resume training windows changed")
        model.load_state_dict(resumed["model"])
        optim.load_state_dict(resumed["optimizer"])
        config.update(old)
        start_step = old["completed_steps"]
    stream = ChainStream(
        train_rows,
        (args.steps - start_step) * local_accum,
        args.seed + rank * 100003,
        task=task,
        start_index=start_step * local_accum,
        window_size=window_size,
        window_overlap=window_overlap,
    )
    loader = iter(
        DataLoader(
            stream,
            batch_size=None,
            num_workers=args.workers,
            pin_memory=torch.device(args.device).type == "cuda",
            persistent_workers=args.workers > 0,
        )
    )
    out = Path(args.out)
    config.update(
        architecture_version=2,
        train_window=window_size,
        window_overlap=window_overlap,
        window_scope="local_training_only" if window_size else "full_chain",
        grad_accum=local_accum * world_size,
        workers=args.workers,
        warmup_steps=min(args.warmup_steps, args.steps),
        patience=args.patience,
        valid_every=args.valid_every,
        checkpoint_selection="final_step" if fixed_steps else "validation",
        backbone_stage0=backbone_stage0,
        omni=omni,
        plm_cache=None if plm_cache is None else str(plm_cache),
        training_groups=sorted({r["group"] for r in train_rows}),
        split_hash=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
    )
    start = time.monotonic()
    best = float("inf")
    stale = tokens = 0
    schedule = hashlib.sha256()
    schedule_events = []
    if resumed is not None:
        best, stale = resumed["best"], resumed["stale"]
        tokens = config["train_tokens"]
        schedule_events = resumed["rank_schedules"][rank]
        for event in schedule_events:
            schedule.update(event.encode())
    previous_elapsed = 0.0 if resumed is None else resumed["elapsed_s"]
    for step in range(start_step + 1, args.steps + 1):
        optim.zero_grad(set_to_none=True)
        lr = args.lr * lr_multiplier(step, args.steps, config["warmup_steps"])
        for group in optim.param_groups:
            group["lr"] = lr
        running = 0.0
        step_tokens = 0
        for _ in range(local_accum):
            group, seed, s = next(loader)
            torch.manual_seed(seed)
            step_tokens += s["seq_target"].numel() * args.slots
            event = json.dumps([group, seed, s["frame_id"].tolist(), s["role"].tolist()])
            if "window_start" in s:
                event = json.dumps([event, int(s["window_start"]), int(s["window_parent_length"])])
            schedule_events.append(event)
            schedule.update(event.encode())
            sample = {k: v.to(args.device, non_blocking=True) for k, v in s.items()}
            obj = loss(
                model,
                sample,
                config["kobs"],
                args.slots,
                seed,
                context_mode=context_mode,
                backbone_stage0=backbone_stage0,
                omni=omni,
                plm_cache=plm_cache,
            )
            if not torch.isfinite(obj):
                raise FloatingPointError("Nonfinite training objective")
            (obj / local_accum).backward()
            running += obj.detach().item() / local_accum
        if is_dist:
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world_size)
            stats_t = torch.tensor(
                [running, float(step_tokens)], dtype=torch.float64, device=args.device
            )
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            running = float(stats_t[0].item() / world_size)
            tokens += int(round(stats_t[1].item()))
        else:
            tokens += step_tokens
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optim.step()
        metrics = {
            "step": step,
            "lr": lr,
            "loss": running,
            "gradient_norm": norm.item(),
            "elapsed_s": previous_elapsed + time.monotonic() - start,
        }
        config.update(
            completed_steps=step,
            train_tokens=tokens,
            train_schedule=schedule.hexdigest(),
        )
        stop_now = False
        if fixed_steps:
            if step == args.steps and rank == 0:
                config.update(best_step=step)
                save(dict(model=model.state_dict(), **config), out / "model.pt")
        elif step % args.valid_every == 0 or step == args.steps:
            if rank == 0:
                metrics["val_loss"] = validate(
                    model,
                    valid_rows,
                    config["kobs"],
                    args.slots,
                    args.seed,
                    args.device,
                    task=task,
                    context_mode=context_mode,
                    backbone_stage0=backbone_stage0,
                    omni=omni,
                    plm_cache=plm_cache,
                )
                if metrics["val_loss"] < best:
                    best = metrics["val_loss"]
                    stale = 0
                    config.update(best_step=step, best_val_loss=best)
                    save(dict(model=model.state_dict(), **config), out / "model.pt")
                else:
                    stale += 1
                stop_now = stale >= args.patience
            if is_dist:
                stop_flag = [stop_now]
                dist.broadcast_object_list(stop_flag, src=0)
                stop_now = bool(stop_flag[0])
        else:
            stop_now = stale >= args.patience
        if step % args.valid_every == 0 or step == args.steps or stop_now:
            rank_schedules = [None] * world_size
            if is_dist:
                dist.all_gather_object(rank_schedules, schedule_events)
            else:
                rank_schedules[0] = schedule_events
            if rank == 0:
                save(dict(model=model.state_dict(), optimizer=optim.state_dict(),
                          metadata=config, best=best, stale=stale,
                          elapsed_s=metrics["elapsed_s"], rank_schedules=rank_schedules),
                     out / "latest.pt")
        if rank == 0:
            with (out / "train.jsonl").open("a") as stream_out:
                print(json.dumps(metrics), file=stream_out)
        if stop_now:
            break
    if rank == 0:
        config["training_complete"] = True
        (out / "run.json").write_text(json.dumps(config, indent=2))
