"""Finite-size Bethe-ansatz ground-state energies for the periodic XXX chain.

Hamiltonian convention:
    H = sum_i S_i . S_{i+1},  J=1, periodic boundary conditions.

For an even chain at zero magnetization M=L/2, the antiferromagnetic ground
state has real rapidities.  We solve the logarithmic Bethe equations

    L theta_1(lambda_j)
      - sum_{k != j} theta_2(lambda_j-lambda_k) = 2 pi I_j,

with theta_n(x)=2 atan(2x/n) and the consecutive ground-state Bethe numbers.
The energy is

    E = L/4 - sum_j 1/[2(lambda_j^2+1/4)].

The Newton matrix is the Gaudin matrix, evaluated analytically.  No exact
Hilbert-space diagonalization is involved, so L can be much larger than the
ED reference sizes.
"""
from __future__ import annotations

import math
import numpy as np


def ground_state_bethe_numbers(L: int) -> np.ndarray:
    """Consecutive Bethe quantum numbers for the even-L, Sz=0 ground state."""
    L = int(L)
    if L < 4 or L % 2:
        raise ValueError("Bethe ground-state helper requires even L >= 4")
    M = L // 2
    if M % 2 == 0:
        # Half-odd integers.
        return np.arange(-M / 2 + 0.5, M / 2, 1.0, dtype=float)
    # Integers.
    return np.arange(-(M - 1) / 2, (M - 1) / 2 + 1, 1.0, dtype=float)


def _theta(n: float, x: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctan(2.0 * x / n)


def _kernel(n: float, x: np.ndarray) -> np.ndarray:
    # d theta_n / dx
    return 4.0 * n / (n * n + 4.0 * x * x)


def _residual(L: int, I: np.ndarray, lam: np.ndarray) -> np.ndarray:
    diff = lam[:, None] - lam[None, :]
    scat = _theta(2.0, diff)
    np.fill_diagonal(scat, 0.0)
    return L * _theta(1.0, lam) - scat.sum(axis=1) - 2.0 * math.pi * I


def _gaudin(L: int, lam: np.ndarray) -> np.ndarray:
    diff = lam[:, None] - lam[None, :]
    k2 = _kernel(2.0, diff)
    np.fill_diagonal(k2, 0.0)
    G = k2.copy()  # off diagonal: +K_2(lambda_j-lambda_k)
    diag = L * _kernel(1.0, lam) - k2.sum(axis=1)
    np.fill_diagonal(G, diag)
    return G


def solve_ground_state(
    L: int,
    *,
    tol: float = 2e-12,
    max_iter: int = 50,
    max_backtrack: int = 24,
) -> dict:
    """Solve the finite periodic-chain ground state and return energy/rapidities.

    The initial guess is the noninteracting momentum map.  A damped Newton
    iteration using the analytic Gaudin matrix is robust for the reference
    sizes generated with this project (tested through L=512).
    """
    L = int(L)
    I = ground_state_bethe_numbers(L)
    lam = 0.5 * np.tan(math.pi * I / L)

    last = float("inf")
    for it in range(1, max_iter + 1):
        f = _residual(L, I, lam)
        norm = float(np.max(np.abs(f)))
        last = norm
        if norm <= tol:
            break
        step = np.linalg.solve(_gaudin(L, lam), f)
        alpha = 1.0
        accepted = False
        for _ in range(max_backtrack):
            trial = lam - alpha * step
            ntrial = float(np.max(np.abs(_residual(L, I, trial))))
            if ntrial < norm:
                lam = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            # At large L the residual can already be at floating-point noise.
            if norm <= 10.0 * tol:
                break
            raise RuntimeError(f"Bethe Newton line search stalled at L={L}, residual={norm:g}")
    else:
        raise RuntimeError(f"Bethe equations did not converge for L={L}; residual={last:g}")

    residual = float(np.max(np.abs(_residual(L, I, lam))))
    E = L / 4.0 - np.sum(1.0 / (2.0 * (lam * lam + 0.25)))
    return {
        "L": L,
        "N": L,
        "E_total": float(E),
        "E_per_site": float(E / L),
        "residual_max": residual,
        "iterations": it,
        "rapidities": np.ascontiguousarray(lam),
        "bethe_numbers": np.ascontiguousarray(I),
    }
