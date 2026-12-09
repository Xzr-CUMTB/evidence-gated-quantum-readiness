from __future__ import annotations

import math

from dataclasses import dataclass

from typing import Iterable

import numpy as np

import torch

HORIZONS = np.asarray([5.0, 10.0, 20.0, 30.0, 60.0, 90.0, 120.0])


def discrete_survival_nll(
    hazard_logits: torch.Tensor,
    event_bin: torch.Tensor,
    observed_bins: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Right-censored discrete-time survival negative log likelihood.

    event_bin is -1 for right-censored windows and 0..K-1 for events.
    observed_bins gives the number of fully observed intervals for censoring.
    """
    h = torch.sigmoid(hazard_logits).clamp(1e-6, 1 - 1e-6)
    losses = []
    for i in range(h.shape[0]):
        e = int(event_bin[i].item())
        if e >= 0:
            loss = -torch.log1p(-h[i, :e]).sum() - torch.log(h[i, e])
        else:
            m = int(observed_bins[i].item())
            loss = -torch.log1p(-h[i, :m]).sum()
        losses.append(loss)
    out = torch.stack(losses)
    if sample_weight is not None:
        out = out * sample_weight
        return out.sum() / sample_weight.sum().clamp_min(1e-9)
    return out.mean()


def alarm_latch(
    time_s: Iterable[float],
    risk: Iterable[float],
    threshold: float,
    persistence_s: float,
    reset_threshold: float | None = None,
    reset_persistence_s: float = 0.0,
) -> list[tuple[float, float]]:
    t = np.asarray(list(time_s), dtype=float)
    r = np.asarray(list(risk), dtype=float)
    reset_threshold = threshold if reset_threshold is None else reset_threshold
    intervals: list[tuple[float, float]] = []
    state, above, below, start = "OFF", None, None, None
    for ti, ri in zip(t, r):
        if state == "OFF":
            if ri >= threshold:
                above = ti if above is None else above
                if ti - above >= persistence_s:
                    state, start, above = "ON", above, None
            else:
                above = None
        else:
            if ri < reset_threshold:
                below = ti if below is None else below
                if ti - below >= reset_persistence_s:
                    intervals.append((float(start), float(ti)))
                    state, start, below = "OFF", None, None
            else:
                below = None
    if state == "ON" and start is not None and len(t):
        intervals.append((float(start), float(t[-1])))
    return intervals


class FixedCausalTemporalEncoder(torch.nn.Module):
    """Shared four-block causal encoder used for the quantum pilot cache.

    Its random weights are frozen in STEP 3A, so no outer-test information can
    affect the latent representation. Trainable TCN uses the same topology.
    """

    def __init__(self, in_channels: int, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        widths, dilations = [48, 64, 96, 96], [1, 2, 4, 8]
        blocks = []
        c = in_channels
        for width, dilation in zip(widths, dilations):
            conv = torch.nn.Conv1d(c, width, 3, dilation=dilation)
            torch.nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
            blocks.append(conv)
            c = width
        self.blocks = torch.nn.ModuleList(blocks)
        self.project = torch.nn.Linear(96, 8)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.blocks:
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            y = torch.nn.functional.pad(x, (pad, 0))
            x = torch.nn.functional.silu(conv(y))
        x = torch.nn.functional.adaptive_avg_pool1d(x, 8).transpose(1, 2)
        return self.project(x)


@dataclass(frozen=True)
class QuantumControls:
    input_scale_y: float = 0.8
    input_scale_z: float = 0.6
    entangling_phase: float = 0.18
    monitoring_strength_eta: float = 0.10
    memory_reset_strength: float = 0.02
    readout_temperature: float = 1.0
    ring_coupling: float = 1.0
    long_range_coupling: float = 0.5


def _wire_pairs(n_qubits: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    ring = sorted(set(tuple(sorted((q, (q + 1) % n_qubits))) for q in range(n_qubits)))
    long = (
        sorted(
            set(tuple(sorted((q, (q + n_qubits // 2) % n_qubits))) for q in range(n_qubits))
        )
        if n_qubits >= 4
        else []
    )
    return ring, long


def _bit_z_table(n_qubits: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(2**n_qubits, device=device)
    cols = []
    for q in range(n_qubits):
        bit = (idx >> (n_qubits - 1 - q)) & 1
        cols.append(1.0 - 2.0 * bit.float())
    return torch.stack(cols, dim=1)


def _apply_local_unitary(
    rho: torch.Tensor, unitary: torch.Tensor, q: int, n: int
) -> torch.Tensor:
    d = 2**n
    mask = 1 << (n - 1 - q)
    idx0 = torch.arange(d, device=rho.device)
    idx0 = idx0[(idx0 & mask) == 0]
    idx1 = idx0 | mask
    out = rho.clone()
    r0, r1 = rho[:, idx0, :], rho[:, idx1, :]
    out[:, idx0, :] = unitary[:, 0, 0, None, None] * r0 + unitary[:, 0, 1, None, None] * r1
    out[:, idx1, :] = unitary[:, 1, 0, None, None] * r0 + unitary[:, 1, 1, None, None] * r1
    base = out.clone()
    c0, c1 = base[:, :, idx0], base[:, :, idx1]
    out[:, :, idx0] = (
        c0 * unitary[:, 0, 0, None, None].conj() + c1 * unitary[:, 0, 1, None, None].conj()
    )
    out[:, :, idx1] = (
        c0 * unitary[:, 1, 0, None, None].conj() + c1 * unitary[:, 1, 1, None, None].conj()
    )
    return out


def _apply_amplitude_damping(rho: torch.Tensor, eta: float, q: int, n: int) -> torch.Tensor:
    if eta <= 0:
        return rho
    d = 2**n
    mask = 1 << (n - 1 - q)
    idx0 = torch.arange(d, device=rho.device)
    idx0 = idx0[(idx0 & mask) == 0]
    idx1 = idx0 | mask
    ix00 = (idx0[:, None], idx0[None, :])
    ix01 = (idx0[:, None], idx1[None, :])
    ix10 = (idx1[:, None], idx0[None, :])
    ix11 = (idx1[:, None], idx1[None, :])
    old00 = rho[:, ix00[0], ix00[1]].clone()
    old01 = rho[:, ix01[0], ix01[1]].clone()
    old10 = rho[:, ix10[0], ix10[1]].clone()
    old11 = rho[:, ix11[0], ix11[1]].clone()
    out = rho.clone()
    root = math.sqrt(1.0 - eta)
    out[:, ix00[0], ix00[1]] = old00 + eta * old11
    out[:, ix01[0], ix01[1]] = root * old01
    out[:, ix10[0], ix10[1]] = root * old10
    out[:, ix11[0], ix11[1]] = (1.0 - eta) * old11
    return out


def density_reservoir_features(
    tokens: torch.Tensor,
    n_qubits: int = 8,
    depth: int = 3,
    controls: QuantumControls = QuantumControls(),
) -> torch.Tensor:
    """Exact batched mixed-state reservoir with local amplitude damping."""
    if tokens.ndim != 3 or tokens.shape[1] != 8 or tokens.shape[2] != 8:
        raise ValueError("tokens must have shape B x 8 x 8")
    b, d = tokens.shape[0], 2**n_qubits
    cdtype = torch.complex64 if tokens.dtype == torch.float32 else torch.complex128
    rho = torch.zeros((b, d, d), dtype=cdtype, device=tokens.device)
    rho[:, 0, 0] = 1.0
    ztable = _bit_z_table(n_qubits, tokens.device).to(tokens.dtype)
    ring, long = _wire_pairs(n_qubits)
    energy = torch.zeros(d, dtype=tokens.dtype, device=tokens.device)
    for i, j in ring:
        energy += controls.ring_coupling * ztable[:, i] * ztable[:, j]
    for i, j in long:
        energy += controls.long_range_coupling * ztable[:, i] * ztable[:, j]
    phase = torch.exp((-0.5j * controls.entangling_phase * depth) * energy.to(cdtype))
    eta_eff = 1.0 - (1.0 - controls.monitoring_strength_eta) * (
        1.0 - controls.memory_reset_strength
    )
    for token in tokens.unbind(dim=1):
        for q in range(n_qubits):
            val = torch.tanh(token[:, q % token.shape[1]])
            ay, az = controls.input_scale_y * val, controls.input_scale_z * val
            c, s = torch.cos(ay / 2), torch.sin(ay / 2)
            e0, e1 = torch.exp(-0.5j * az.to(cdtype)), torch.exp(0.5j * az.to(cdtype))
            u = torch.empty((b, 2, 2), dtype=cdtype, device=tokens.device)
            u[:, 0, 0], u[:, 0, 1] = e0 * c, -e0 * s
            u[:, 1, 0], u[:, 1, 1] = e1 * s, e1 * c
            rho = _apply_local_unitary(rho, u, q, n_qubits)
        rho = rho * phase[None, :, None] * phase.conj()[None, None, :]
        for q in range(n_qubits):
            rho = _apply_amplitude_damping(rho, eta_eff, q, n_qubits)
    diag = torch.diagonal(rho, dim1=1, dim2=2).real
    feats = [diag @ ztable]
    xfeats = []
    ids = torch.arange(d, device=tokens.device)
    for q in range(n_qubits):
        mask = 1 << (n_qubits - 1 - q)
        xfeats.append(rho[:, ids, ids ^ mask].sum(dim=1).real)
    feats.append(torch.stack(xfeats, dim=1))
    zz = [diag @ (ztable[:, i] * ztable[:, j]) for i, j in ring]
    feats.append(torch.stack(zz, dim=1))
    return torch.cat(feats, dim=1)
