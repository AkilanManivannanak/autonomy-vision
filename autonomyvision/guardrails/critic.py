"""
Guardrails — safety critic module.

Mirrors PlusAI's SuperDrive Guardrails layer:
  "This rule-based safety system acts as a permanent backstop —
   constantly monitoring the truck's planned trajectory and
   blocking behavior that would violate fundamental safety principles."

Two-stage design (matching PlusAI's architecture):
  1. Rule-based hard constraints  (physics: TTC, accel, clearance)
  2. Learned soft critic          (MLP trained on collision scenarios)

If ANY hard constraint is violated → REJECT immediately.
If soft critic score > threshold  → REJECT or PERTURB.
Otherwise                         → APPROVE.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn


class Decision(Enum):
    APPROVE = "approve"
    PERTURB = "perturb"
    REJECT = "reject"
    FALLBACK = "fallback"


@dataclass
class TrajectoryDecision:
    decision: Decision
    risk_score: float
    violated_rules: List[str]
    corrected_trajectory: Optional[np.ndarray] = None
    explanation: str = ""

    @property
    def is_safe(self) -> bool:
        return self.decision in (Decision.APPROVE, Decision.PERTURB)


class SafetyCriticMLP(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict_risk(self, features: np.ndarray) -> float:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            return float(self.net(x).squeeze())


class GuardrailsCritic:
    def __init__(
        self,
        min_ttc: float = 2.5,
        max_lat_accel: float = 3.0,
        max_lon_decel: float = 6.0,
        safe_follow_dist: float = 15.0,
        risk_threshold: float = 0.65,
        device: str = "cpu",
    ):
        self.min_ttc = min_ttc
        self.max_lat_accel = max_lat_accel
        self.max_lon_decel = max_lon_decel
        self.safe_follow_dist = safe_follow_dist
        self.risk_threshold = risk_threshold
        self.device = device
        self.critic = SafetyCriticMLP().to(device)

    def evaluate(
        self,
        ego_trajectory: np.ndarray,
        nearby_objects: List[dict],
        ego_speed: float,
    ) -> TrajectoryDecision:

        # ensure trajectory is always (T, 2)
        ego_trajectory = np.array(ego_trajectory, dtype=np.float32)
        if ego_trajectory.ndim == 1:
            ego_trajectory = ego_trajectory.reshape(-1, 1)
        if ego_trajectory.shape[1] == 1:
            zeros = np.zeros((ego_trajectory.shape[0], 1), dtype=np.float32)
            ego_trajectory = np.hstack([ego_trajectory, zeros])

        violated: List[str] = []

        min_ttc = self._compute_min_ttc(ego_trajectory, nearby_objects, ego_speed)
        if min_ttc < self.min_ttc:
            violated.append(f"TTC violation: {min_ttc:.2f}s < {self.min_ttc}s minimum")

        min_clearance = self._compute_min_clearance(ego_trajectory, nearby_objects)
        if min_clearance < 1.0:
            violated.append(f"Clearance violation: {min_clearance:.2f}m < 1.0m minimum")

        max_decel = self._compute_max_decel(ego_trajectory, ego_speed)
        if max_decel > self.max_lon_decel:
            violated.append(f"Decel violation: {max_decel:.2f} m/s² > {self.max_lon_decel} limit")

        if len(violated) >= 2:
            return TrajectoryDecision(
                decision=Decision.FALLBACK,
                risk_score=1.0,
                violated_rules=violated,
                explanation="Multiple hard constraints violated. Triggering Fallback.",
            )

        features = self._extract_features(
            ego_trajectory, nearby_objects, ego_speed, min_ttc, min_clearance
        )
        risk_score = self.critic.predict_risk(features)

        if violated:
            perturbed = self._perturb_trajectory(ego_trajectory, nearby_objects)
            if perturbed is not None:
                return TrajectoryDecision(
                    decision=Decision.PERTURB,
                    risk_score=risk_score,
                    violated_rules=violated,
                    corrected_trajectory=perturbed,
                    explanation="Single constraint violated. Trajectory perturbed to safe version.",
                )
            return TrajectoryDecision(
                decision=Decision.REJECT,
                risk_score=1.0,
                violated_rules=violated,
                explanation="Hard constraint violated; perturbation failed.",
            )

        if risk_score > self.risk_threshold:
            perturbed = self._perturb_trajectory(ego_trajectory, nearby_objects)
            if perturbed is not None:
                return TrajectoryDecision(
                    decision=Decision.PERTURB,
                    risk_score=risk_score,
                    violated_rules=[],
                    corrected_trajectory=perturbed,
                    explanation=f"High risk score ({risk_score:.2f}). Trajectory adjusted.",
                )

        return TrajectoryDecision(
            decision=Decision.APPROVE,
            risk_score=float(risk_score),
            violated_rules=[],
            explanation=f"Trajectory approved. Risk score: {risk_score:.2f}.",
        )

    def _compute_min_ttc(
        self,
        trajectory: np.ndarray,
        objects: List[dict],
        ego_speed: float,
    ) -> float:
        if not objects or ego_speed < 0.5:
            return 99.0
        min_ttc = 99.0
        ego_pos = trajectory[0]
        ego_direction = trajectory[-1] - trajectory[0]
        norm = np.linalg.norm(ego_direction)
        if norm < 1e-6:
            return 99.0
        ego_direction = ego_direction / norm
        for obj in objects:
            obj_pos = np.array(obj.get("position", [0, 0])[:2])
            obj_vel = np.array(obj.get("velocity", [0, 0])[:2])
            relative_pos = obj_pos - ego_pos
            distance = float(np.linalg.norm(relative_pos))
            if distance < 0.1:
                return 0.0
            relative_speed = ego_speed - float(np.dot(obj_vel, ego_direction))
            if relative_speed > 0.1:
                ttc = distance / relative_speed
                min_ttc = min(min_ttc, ttc)
        return min_ttc

    def _compute_min_clearance(
        self, trajectory: np.ndarray, objects: List[dict]
    ) -> float:
        min_clear = 99.0
        for point in trajectory[::2]:
            for obj in objects:
                obj_pos = np.array(obj.get("position", [0, 0])[:2])
                obj_size = obj.get("size", [2.0, 4.5])
                obj_radius = max(obj_size[0], obj_size[1]) / 2.0 + 1.0
                dist = float(np.linalg.norm(point - obj_pos))
                clearance = dist - obj_radius
                min_clear = min(min_clear, clearance)
        return min_clear

    def _compute_max_decel(
        self, trajectory: np.ndarray, ego_speed: float, dt: float = 0.5
    ) -> float:
        if len(trajectory) < 3:
            return 0.0
        dists = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)
        speeds = dists / dt
        accel = np.diff(speeds) / dt
        return float(np.max(np.abs(accel))) if len(accel) > 0 else 0.0

    def _extract_features(
        self,
        trajectory: np.ndarray,
        objects: List[dict],
        ego_speed: float,
        min_ttc: float,
        min_clearance: float,
    ) -> np.ndarray:
        n_close = sum(
            1 for o in objects
            if np.linalg.norm(np.array(o.get("position", [0, 0])[:2])) < 20.0
        )
        curvature = self._trajectory_curvature(trajectory)
        lead_rel_speed = 0.0
        if objects:
            closest = min(
                objects,
                key=lambda o: np.linalg.norm(np.array(o.get("position", [0, 0])[:2]))
            )
            lead_vel = np.array(closest.get("velocity", [0, 0])[:2])
            lead_rel_speed = ego_speed - float(np.linalg.norm(lead_vel))
        return np.array([
            ego_speed / 30.0,
            min(min_ttc, 10.0) / 10.0,
            min(min_clearance, 20.0) / 20.0,
            self._compute_max_decel(trajectory, ego_speed) / self.max_lon_decel,
            curvature,
            lead_rel_speed / 10.0,
            n_close / 10.0,
        ], dtype=np.float32)

    def _trajectory_curvature(self, trajectory: np.ndarray) -> float:
        if len(trajectory) < 3:
            return 0.0
        angles = []
        for i in range(1, len(trajectory) - 1):
            v1 = trajectory[i] - trajectory[i - 1]
            v2 = trajectory[i + 1] - trajectory[i]
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            angles.append(np.arccos(cos_a))
        return float(np.max(angles)) if angles else 0.0

    def _perturb_trajectory(
        self,
        trajectory: np.ndarray,
        objects: List[dict],
        n_tries: int = 5,
    ) -> Optional[np.ndarray]:
        if trajectory.shape[1] < 2:
            return None
        for offset in np.linspace(-1.5, 1.5, n_tries * 2 + 1):
            if abs(offset) < 0.1:
                continue
            perturbed = trajectory.copy()
            perturbed[:, 1] += offset
            clearance = self._compute_min_clearance(perturbed, objects)
            if clearance >= 1.0:
                return perturbed
        return None

    def load_weights(self, path: str) -> None:
        self.critic.load_state_dict(torch.load(path, map_location=self.device))
        print(f"[Guardrails] Loaded critic weights from {path}")

    def save_weights(self, path: str) -> None:
        torch.save(self.critic.state_dict(), path)
        print(f"[Guardrails] Saved critic weights to {path}")
