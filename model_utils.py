"""Shared model utilities for the nonlinear load-fitting project."""

from __future__ import annotations

import numpy as np


def phi_linear(params: np.ndarray, t_hours: np.ndarray) -> np.ndarray:
    """Simple 24h-periodic linear sinusoid."""
    a0, a1, a2 = params
    ang = 2 * np.pi * t_hours / 24.0
    return a0 + a1 * np.sin(ang) + a2 * np.cos(ang)


def phi_nonlinear(params: np.ndarray, t_hours: np.ndarray) -> np.ndarray:
    """Nonlinear model with decaying bump after t0."""
    a0, a1, a2, b, beta, t0 = params
    ang = 2 * np.pi * t_hours / 24.0
    u = np.clip(t_hours - t0, 0.0, None)
    bump = b * np.exp(-beta * u)
    return a0 + a1 * np.sin(ang) + a2 * np.cos(ang) + bump


def residual_nonlinear(params: np.ndarray, t_hours: np.ndarray, y: np.ndarray) -> np.ndarray:
    return phi_nonlinear(params, t_hours) - y


def jacobian_nonlinear(params: np.ndarray, t_hours: np.ndarray) -> np.ndarray:
    """Analytic Jacobian of residuals w.r.t parameters."""
    a0, a1, a2, b, beta, t0 = params
    ang = 2 * np.pi * t_hours / 24.0
    s = np.sin(ang)
    c = np.cos(ang)
    u = np.clip(t_hours - t0, 0.0, None)
    exp_term = np.exp(-beta * u)
    j = np.zeros((t_hours.shape[0], 6))
    j[:, 0] = 1.0
    j[:, 1] = s
    j[:, 2] = c
    j[:, 3] = exp_term
    j[:, 4] = -b * u * exp_term
    # derivative wrt t0 only where t > t0
    j[:, 5] = np.where(t_hours > t0, b * beta * exp_term, 0.0)
    return j


def objective(params: np.ndarray, t_hours: np.ndarray, y: np.ndarray) -> float:
    r = residual_nonlinear(params, t_hours, y)
    return 0.5 * np.dot(r, r)


def gradient(params: np.ndarray, t_hours: np.ndarray, y: np.ndarray) -> np.ndarray:
    r = residual_nonlinear(params, t_hours, y)
    j = jacobian_nonlinear(params, t_hours)
    return j.T @ r


def design_matrix_linear(t_hours: np.ndarray) -> np.ndarray:
    ang = 2 * np.pi * t_hours / 24.0
    return np.column_stack(
        [
            np.ones_like(t_hours),
            np.sin(ang),
            np.cos(ang),
        ]
    )
