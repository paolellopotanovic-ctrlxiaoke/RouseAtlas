"""CALVADOS2 oracle with safe periodic initialization and per-frame resume.

Force field, temperature, friction, time steps, equilibration and sampling
intervals are inherited from the sealed reference. The only geometry change
is a nonoverlapping initial helix when the extended chain exceeds the box.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from gpu_lease import gpu_lease


def initial_positions(n, box):
    xyz = np.zeros((n, 3))
    if (n - 1) * .38 <= box - 3.9:
        xyz[:, 2] = (np.arange(n) - (n - 1) / 2) * .38
        return xyz, 'reference_extended'
    radius, pitch = box / 4, 5.
    low, high = 0., .38 / radius
    for _ in range(60):
        theta = (low + high) / 2
        bond = math.hypot(2 * radius * math.sin(theta / 2), pitch * theta / (2 * math.pi))
        if bond < .38:
            low = theta
        else:
            high = theta
    angle = np.arange(n) * ((low + high) / 2)
    xyz[:, 0] = radius * np.cos(angle)
    xyz[:, 1] = radius * np.sin(angle)
    xyz[:, 2] = pitch * angle / (2 * math.pi)
    return xyz - xyz.mean(0), 'nonoverlapping_periodic_helix'


def simulate_resumable(reference, sequence, charge_n, charge_c, seed, frames, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    stride = 7000 if len(sequence) < 150 else math.ceil(3e-4 * len(sequence)**2) * 1000
    system = reference.__globals__['system_for'](sequence, charge_n, charge_c)
    for i, force in enumerate(system.getForces()):
        force.setForceGroup(i)  # Preserve distinct 2/4 nm cutoffs on CUDA.
    temp = reference.__globals__['TEMPERATURE']
    integrator = mm.LangevinMiddleIntegrator(temp, .01, .005)
    integrator.setRandomNumberSeed(seed)
    with gpu_lease([0]):
        context = mm.Context(system, integrator, mm.Platform.getPlatformByName('CUDA'),
                             {'DeviceIndex': '0', 'Precision': 'mixed'})
    checkpoint, state = work / 'context.chk', work / 'progress.json'
    metadata = {'sequence': sequence, 'seed': seed, 'frames': frames, 'stride': stride,
                'openmm_version': mm.version.version, 'precision': 'mixed'}
    if checkpoint.exists() and state.exists():
        previous = json.loads(state.read_text())
        if any(previous[k] != v for k, v in metadata.items()):
            raise ValueError('Checkpoint protocol mismatch')
        with gpu_lease([0]):
            context.loadCheckpoint(checkpoint.read_bytes())
        done = previous['completed_frames']
        init_kind = previous['initialization']
    else:
        box = system.getDefaultPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometer)
        xyz, init_kind = initial_positions(len(sequence), box)
        with gpu_lease([0]):
            context.setPositions(xyz)
            context.setVelocitiesToTemperature(temp, seed ^ 0x61B0A7)
            integrator.step(10000)
            integrator.setStepSize(.01)
            integrator.step(20 * stride)
        done = 0
    for i in range(done, frames):
        with gpu_lease([0]):
            integrator.step(stride)
            pos = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            checkpoint_bytes = context.createCheckpoint()
        coords = ((pos - pos.mean(0)) * 10).astype(np.float32)
        bonds = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        if not np.isfinite(coords).all() or not np.all(bonds < 5.):
            raise ValueError(f'Invalid oracle frame {i}: max bond {bonds.max()} A')
        np.save(work / f'frame_{i:04d}.npy', coords, allow_pickle=False)
        # Checkpoint bytes + progress share a single atomic publication directory.
        # Keep one prior checkpoint to recover a crash between the two renames.
        generation = work / f'checkpoint_{i:04d}'
        generation.mkdir(exist_ok=True)
        (generation / 'context.chk').write_bytes(checkpoint_bytes)
        (generation / 'progress.json').write_text(json.dumps({**metadata, 'completed_frames': i+1,
            'initialization': init_kind, 'updated': time.time()}))
        link = work / 'latest.tmp'
        link.unlink(missing_ok=True)
        link.symlink_to(generation.name)
        link.replace(work / 'latest')
        # Read resume state through the atomic symlink on the next invocation.
        for name in ('context.chk', 'progress.json'):
            target = work / name
            if not target.is_symlink():
                target.unlink(missing_ok=True)
                target.symlink_to('latest/' + name)
        old = work / f'checkpoint_{i-1:04d}'
        if old.exists():
            for p in old.iterdir():
                p.unlink()
            old.rmdir()
        if (i+1) % 10 == 0:
            print(json.dumps({'event': 'oracle_frames', 'work': str(work), 'completed': i+1,
                              'total': frames, 'initialization': init_kind}), flush=True)
    coordinates = np.stack([np.load(work / f'frame_{i:04d}.npy', allow_pickle=False) for i in range(frames)])
    return coordinates, stride, init_kind
