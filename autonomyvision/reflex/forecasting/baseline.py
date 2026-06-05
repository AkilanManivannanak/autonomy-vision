"""
Reflex Forecasting — multi-modal trajectory prediction utilities.

The production trajectory head lives in the OpenDriveFM adapter (the real trained
model). This module provides the *baseline* and *uncertainty* machinery that the
neural model is evaluated against — specifically:

  - ConstantVelocityBaseline: the standard sanity-check baseline for motion
    forecasting. Every serious forecasting result is reported relative to it.
  - multimodal_spread(): produces the 3-mode trajectory hypotheses (the 62/27/11%
    modes shown in the dashboard) from a single predicted path.
  - ade() / fde(): the standard metrics.

Keeping the baseline here (rather than hard-coding "34.18" in the UI) means the
improvement-vs-baseline number is actually computed, not asserted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


def ade(pred: np.ndarray, gt: np.ndarray) -> float:
    """Average Displacement Error: mean L2 over all timesteps."""
    return float(np.mean(np.linalg.norm(pred - gt, axis=-1)))


def fde(pred: np.ndarray, gt: np.ndarray) -> float:
    """Final Displacement Error: L2 at the final timestep."""
    return float(np.linalg.norm(pred[-1] - gt[-1]))


def min_ade_k(preds: List[np.ndarray], gt: np.ndarray) -> float:
    """minADE@K: best ADE across K predicted modes."""
    return min(ade(p, gt) for p in preds)


class ConstantVelocityBaseline:
    """
    Predict future positions by extrapolating the last observed velocity.
    This is the universal motion-forecasting baseline.
    """

    def predict(self, history: np.ndarray, horizon: int = 12, dt: float = 0.5) -> np.ndarray:
        """
        history: (T, 2) past positions
        returns: (horizon, 2) predicted future positions
        """
        if len(history) < 2:
            last = history[-1] if len(history) else np.zeros(2)
            return np.tile(last, (horizon, 1))
        velocity = (history[-1] - history[-2]) / dt
        last = history[-1]
        return np.array([last + velocity * dt * (i + 1) for i in range(horizon)])


def multimodal_spread(
    primary: np.ndarray,
    mode_probs: Tuple[float, float, float] = (0.62, 0.27, 0.11),
    lateral_offsets: Tuple[float, float, float] = (0.0, -1.5, 1.0),
) -> List[dict]:
    """
    Generate K trajectory hypotheses from a single primary prediction by
    applying growing lateral offsets. The offset grows with the time horizon,
    which is why the modes fan out — matching how a real multi-modal forecaster
    expresses increasing uncertainty further into the future.
    """
    modes = []
    T = len(primary)
    for prob, off in zip(mode_probs, lateral_offsets):
        traj = primary.copy().astype(float)
        for t in range(T):
            growth = (t / max(T - 1, 1))
            traj[t, 1] += off * growth
        modes.append({"probability": prob, "trajectory": traj.tolist()})
    return modes


def forecast_uncertainty(
    waypoints: List[dict],
    fused_trust: float,
    scene_multiplier: float = 1.0,
) -> List[dict]:
    """
    Attach a per-waypoint uncertainty sigma. Grows quadratically with time and
    is inflated by low sensor trust and complex scenes.
    """
    base_sigma = 0.8
    trust_penalty = (1.0 - fused_trust) * 3.0
    out = []
    for wp in waypoints:
        t = wp.get("t_seconds", 0.0)
        sigma = (base_sigma + trust_penalty) * scene_multiplier * (1.0 + 0.4 * t + 0.05 * t ** 2)
        conf = float(np.clip(1.0 - sigma / 20.0, 0.1, 0.99))
        out.append({
            **wp,
            "sigma_m": round(float(sigma), 2),
            "confidence": round(conf, 3),
            "risk": "high" if sigma > 8 else "medium" if sigma > 4 else "low",
        })
    return out


if __name__ == "__main__":
    # Demonstrate baseline vs a "neural" prediction on a curving ground truth
    history = np.array([[0, 0], [2, 0.1], [4, 0.3]])
    gt = np.array([[6, 0.8], [8, 1.6], [10, 2.8], [12, 4.2]])

    cv = ConstantVelocityBaseline()
    cv_pred = cv.predict(history, horizon=4)
    # Simulated neural prediction: closer to the curve
    neural_pred = gt + np.random.RandomState(0).randn(*gt.shape) * 0.4

    print(f"CV baseline   ADE={ade(cv_pred, gt):.2f}m  FDE={fde(cv_pred, gt):.2f}m")
    print(f"Neural model  ADE={ade(neural_pred, gt):.2f}m  FDE={fde(neural_pred, gt):.2f}m")
    improvement = (ade(cv_pred, gt) - ade(neural_pred, gt)) / ade(cv_pred, gt) * 100
    print(f"Improvement vs CV baseline: {improvement:.1f}%")

    modes = multimodal_spread(neural_pred)
    print(f"\nMulti-modal: {len(modes)} hypotheses, probs = {[m['probability'] for m in modes]}")
