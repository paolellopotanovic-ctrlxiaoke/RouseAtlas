"""Matrix multiplication placeholder with optional utilization duty limit."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def idle_seconds(busy_seconds, elapsed_seconds, duty):
    return max(0., busy_seconds / duty - elapsed_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu', type=int, nargs='?', default=0)
    parser.add_argument('matrix_size', type=int, nargs='?', default=38000)
    parser.add_argument('--duty', type=float, default=None)
    parser.add_argument('--heartbeat', type=Path)
    parser.add_argument('--duration', type=float, default=None)
    args = parser.parse_args()
    if args.matrix_size <= 0 or (args.duty is not None and not 0 < args.duty <= 1):
        parser.error('Matrix size must be positive; duty must be in (0,1]')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    torch.cuda.set_device(0)
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    first = torch.randn(args.matrix_size, args.matrix_size, device='cuda:0')
    second = torch.randn_like(first)
    output = torch.empty_like(first)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        torch.mm(first, second, out=output)
    torch.cuda.synchronize()
    print(f'GPU={args.gpu} PID={os.getpid()} name={torch.cuda.get_device_name(0)} '
          f'matrix={args.matrix_size} duty={args.duty}', flush=True)
    began = time.monotonic(); last_heartbeat = 0.; batch = 1; cycles = 0
    while running and (args.duration is None or time.monotonic() - began < args.duration):
        cycle_start = time.monotonic()
        start.record()
        for _ in range(batch):
            torch.mm(first, second, out=output)
        end.record(); end.synchronize()
        busy = start.elapsed_time(end) / 1000.
        time.sleep(.01 if args.duty is None else idle_seconds(busy, time.monotonic()-cycle_start, args.duty))
        if args.duty is not None:
            batch = max(1, min(256, round(batch * .10 / max(busy, 1e-6))))
        cycles += 1
        if time.monotonic()-last_heartbeat >= 10:
            status = dict(pid=os.getpid(),gpu=args.gpu,matrix_size=args.matrix_size,duty=args.duty,
                cycles=cycles,last_busy_seconds=busy,allocated_MiB=torch.cuda.memory_allocated()/1024**2,
                updated_unix=time.time())
            if args.heartbeat:
                args.heartbeat.parent.mkdir(parents=True,exist_ok=True)
                temp = args.heartbeat.with_suffix('.tmp')
                temp.write_text(json.dumps(status)+'\n');temp.replace(args.heartbeat)
            print(json.dumps(status),flush=True);last_heartbeat=time.monotonic()
    print(f'GPU={args.gpu} stopped',flush=True)


if __name__ == '__main__':
    main()
