"""Free-chain geometry. The residue axis is always the penultimate axis."""

import math

import torch


def center(x):
    x = x.float()
    return x - x.mean(-2, keepdim=True)


def spectrum(n, prior, device, c0=1.0):
    k = torch.arange(n, device=device, dtype=torch.float32)
    if prior == "white":
        q = torch.ones_like(k)
    elif prior in {"rouse", "screened"}:
        shift = (c0 / n) ** 2 if prior == "screened" else 0.0
        q = (4 * torch.sin(math.pi * k / (2 * n)).square() + shift) * (3 / 3.8**2)
    else:
        raise ValueError(prior)
    q[0] = 0
    return q


def dct(x):
    x = x.float()
    n = x.size(-2)
    phase = torch.arange(n, device=x.device, dtype=x.dtype) * (-math.pi / (2 * n))
    modes = torch.fft.rfft(torch.cat((x, x.flip((-2,))), -2), dim=-2)[..., :n, :]
    scale = torch.full_like(phase, 1 / math.sqrt(2 * n))
    scale[0] = 0.5 / math.sqrt(n)
    return (modes * torch.polar(scale, phase)[:, None]).real


def idct(modes):
    modes = modes.float()
    n = modes.size(-2)
    phase = torch.arange(n, device=modes.device, dtype=modes.dtype) * (
        math.pi / (2 * n)
    )
    scale = torch.full_like(phase, math.sqrt(2 * n))
    scale[0] = 2 * math.sqrt(n)
    freq = modes * torch.polar(scale, phase)[:, None]
    freq = torch.cat((freq, torch.zeros_like(freq[..., :1, :])), -2)
    return torch.fft.irfft(freq, n=2 * n, dim=-2)[..., :n, :]


def noise_like(x, prior):
    q = spectrum(x.size(-2), prior, x.device)
    scale = torch.where(q > 0, q.clamp_min(1e-12).rsqrt(), 0)
    return idct(dct(torch.randn_like(x, dtype=torch.float32)) * scale[:, None])


def energy(error, prior):
    q = spectrum(error.size(-2), prior, error.device)
    return (dct(error).square().sum(-1) * q).mean()


def disk(x):
    a, b, c = x.diff(dim=-2).unfold(-2, 3, 1).unbind(-1)
    u = torch.linalg.cross(a, b)
    v = torch.linalg.cross(b, c)
    norm = lambda t, eps: (t.square().sum(-1) + eps**2).sqrt()
    denom = norm(u, 1e-2) * norm(v, 1e-2)
    sine = (torch.linalg.cross(u, v) * b).sum(-1) / norm(b, 1e-4)
    return torch.stack(((u * v).sum(-1), sine), -1) / denom[..., None]


def rg(x):
    return center(x).square().sum(-1).mean(-1).sqrt()


def rotations(n, device):
    # Normalized Gaussian quaternions induce Haar rotations.
    q = torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(n, 3, 3)
