"""Per-origin tidal regression in hours relative to the last known elevation."""
import numpy as np
import torch

from config import MAX_SURGE, SUBSTEPS_PER_HOUR

TIDAL_CONSTITUENTS = ((12.4206012, 2), (12., 2), (23.9344696, 1), (25.8193417, 1))
PERIODS = tuple(p for p, _ in TIDAL_CONSTITUENTS)
MIN_HISTORY_HOURS = 36


def design(hours, periods=PERIODS):
    cols = [np.ones_like(hours)]
    for period in periods:
        angle = np.asarray(hours, dtype=np.float64) * (2*np.pi/period)
        cols.extend([np.cos(angle), np.sin(angle)])
    return np.column_stack(cols)


def fit_history(hours, elevations, ocean, min_hours=MIN_HISTORY_HOURS, max_cond=50., periods=PERIODS):
    """Return coefficients in metres. Callers supply only history through the origin."""
    hours = np.asarray(hours, dtype=np.float64)
    if (not len(hours) or not np.isfinite(hours).all() or not np.all(np.diff(hours) == 1)
            or elevations.shape != (len(hours), *ocean.shape)):
        raise ValueError('Expected aligned hourly elevation history')
    x = design(hours-hours[-1], periods)
    cond = float(np.linalg.cond(x))
    info = dict(history_hrs=float(len(hours)-1), n_hist_steps=len(hours), cond=cond)
    if len(hours)-1 < min_hours or len(hours) < x.shape[1]:
        return dict(info, status='SKIPPED_INSUFFICIENT_HISTORY'), None
    if not np.isfinite(cond) or cond > max_cond:
        return dict(info, status='SKIPPED_ILL_CONDITIONED'), None
    y = elevations[:, ocean]
    if not ocean.any() or not np.isfinite(y).all() or np.any(np.abs(y) > 50):
        return dict(info, status='SKIPPED_INVALID_HISTORY'), None
    coef = np.zeros((x.shape[1], *ocean.shape), dtype=np.float64)
    coef[:, ocean] = np.linalg.pinv(x) @ y
    return dict(info, status='OK'), coef


def origin_coefficients(hours, heights, topo, origin):
    if not 0 <= origin < len(hours):
        raise ValueError('Invalid forecast origin')
    hist = slice(None, origin+1)
    info, beta = fit_history(hours[hist], heights[hist], np.isfinite(topo) & (topo < 0))
    if beta is None:
        raise ValueError(info['status'])
    return torch.from_numpy(beta.astype(np.float32))


def hourly_tide(beta, step_hour, substeps=SUBSTEPS_PER_HOUR):
    """B x microsteps x 1 x H x W. Never refit during the rollout."""
    if beta is None:
        return None
    if substeps != SUBSTEPS_PER_HOUR:
        raise ValueError('Inconsistent model timestep')
    leads = step_hour + np.arange(1, substeps+1)/substeps
    basis = torch.as_tensor(design(leads), dtype=torch.float32, device=beta.device)
    return torch.einsum('sk,bkhw->bshw', basis, beta.float()).unsqueeze(2) / MAX_SURGE
