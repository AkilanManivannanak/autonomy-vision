"""
Evaluation — PlusAI KPI computation.

Computes PlusAI's exact published metrics on the nuScenes val set:

  SCR  — Safety Case Readiness
         % of scenes where Guardrails passes all safety checks
         PlusAI H2 2025 target: 90.1%

  AMP  — Autonomous Miles Percentage
         % of frames processed fully autonomously (no Guardrails rejection)
         PlusAI H2 2025 target: 99.2%

  RAFT — Remote Assistance-Free Trips
         % of complete scene replays with zero interventions
         PlusAI H2 2025 target: 79.0%

These are the exact KPIs reported in PlusAI's investor filings.
Showing your project's scores vs their published targets demonstrates
you already speak their internal language.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


# PlusAI published H2 2025 targets (from investor filings)
PLUSAI_TARGETS = {
    "scr": 0.901,
    "amp": 0.992,
    "raft": 0.790,
}


@dataclass
class SceneResult:
    bag_id: str
    scene_name: str
    n_frames: int
    autonomous_frames: int       # frames without Guardrails rejection
    guardrails_pass: bool        # SCR: did ALL safety checks pass?
    intervention_count: int      # RAFT: 0 = assistance-free trip
    mAP: Optional[float] = None  # detection mAP if computed
    minADE: Optional[float] = None
    minFDE: Optional[float] = None

    @property
    def amp_score(self) -> float:
        """Autonomous Miles % for this scene."""
        return self.autonomous_frames / max(self.n_frames, 1)

    @property
    def is_raft(self) -> bool:
        """True if this trip needed zero assistance."""
        return self.intervention_count == 0


@dataclass
class EvalReport:
    """
    Full evaluation report — mirrors PlusAI's safety KPI dashboard.
    Benchmarks your project against PlusAI's published H2 2025 targets.
    """
    results: List[SceneResult]

    @property
    def n_scenes(self) -> int:
        return len(self.results)

    @property
    def scr(self) -> float:
        """Safety Case Readiness — % scenes fully passing Guardrails."""
        return sum(1 for r in self.results if r.guardrails_pass) / max(self.n_scenes, 1)

    @property
    def amp(self) -> float:
        """Autonomous Miles Percentage — aggregate across all frames."""
        total = sum(r.n_frames for r in self.results)
        auto = sum(r.autonomous_frames for r in self.results)
        return auto / max(total, 1)

    @property
    def raft(self) -> float:
        """Remote Assistance-Free Trips — % scenes with zero interventions."""
        return sum(1 for r in self.results if r.is_raft) / max(self.n_scenes, 1)

    @property
    def mean_mAP(self) -> Optional[float]:
        scores = [r.mAP for r in self.results if r.mAP is not None]
        return float(np.mean(scores)) if scores else None

    @property
    def mean_minADE(self) -> Optional[float]:
        scores = [r.minADE for r in self.results if r.minADE is not None]
        return float(np.mean(scores)) if scores else None

    def vs_plusai_targets(self) -> Dict[str, dict]:
        """Return a diff table vs PlusAI's published H2 2025 KPIs."""
        return {
            "scr": {
                "ours": round(self.scr * 100, 1),
                "plusai_target": round(PLUSAI_TARGETS["scr"] * 100, 1),
                "delta": round((self.scr - PLUSAI_TARGETS["scr"]) * 100, 1),
                "status": "above" if self.scr >= PLUSAI_TARGETS["scr"] else "below",
            },
            "amp": {
                "ours": round(self.amp * 100, 1),
                "plusai_target": round(PLUSAI_TARGETS["amp"] * 100, 1),
                "delta": round((self.amp - PLUSAI_TARGETS["amp"]) * 100, 1),
                "status": "above" if self.amp >= PLUSAI_TARGETS["amp"] else "below",
            },
            "raft": {
                "ours": round(self.raft * 100, 1),
                "plusai_target": round(PLUSAI_TARGETS["raft"] * 100, 1),
                "delta": round((self.raft - PLUSAI_TARGETS["raft"]) * 100, 1),
                "status": "above" if self.raft >= PLUSAI_TARGETS["raft"] else "below",
            },
        }

    def print_report(self) -> None:
        """Pretty-print the evaluation report."""
        print("\n" + "=" * 60)
        print("  AutonomyVision — Evaluation Report")
        print("  Benchmarked vs PlusAI H2 2025 published KPIs")
        print("=" * 60)
        print(f"  Scenes evaluated : {self.n_scenes}")
        print()

        cmp = self.vs_plusai_targets()
        for metric, v in cmp.items():
            arrow = "▲" if v["status"] == "above" else "▼"
            delta_str = f"{v['delta']:+.1f}pp"
            print(
                f"  {metric.upper():5s}  ours={v['ours']:5.1f}%  "
                f"PlusAI={v['plusai_target']:5.1f}%  "
                f"{arrow} {delta_str}"
            )

        if self.mean_mAP is not None:
            print(f"\n  Detection mAP    : {self.mean_mAP:.3f}")
        if self.mean_minADE is not None:
            print(f"  Forecast minADE  : {self.mean_minADE:.2f}m")
        print("=" * 60 + "\n")

    def to_readme_table(self) -> str:
        """Generate a markdown table for the project README."""
        cmp = self.vs_plusai_targets()
        lines = [
            "## Evaluation Results\n",
            "Benchmarked against PlusAI's published H2 2025 KPIs "
            "(SCR=90.1%, AMP=99.2%, RAFT=79.0%).\n",
            "| Metric | AutonomyVision | PlusAI Target | Delta |",
            "|--------|---------------|---------------|-------|",
        ]
        labels = {"scr": "SCR (Safety Case Readiness)",
                  "amp": "AMP (Autonomous Miles %)",
                  "raft": "RAFT (Assistance-Free Trips)"}
        for k, v in cmp.items():
            arrow = "▲" if v["status"] == "above" else "▼"
            lines.append(
                f"| {labels[k]} | {v['ours']}% | {v['plusai_target']}% "
                f"| {arrow} {v['delta']:+.1f}pp |"
            )
        if self.mean_mAP:
            lines.append(f"| Detection mAP | {self.mean_mAP:.3f} | — | — |")
        return "\n".join(lines)


class Evaluator:
    """
    Evaluator — runs the full eval pipeline on a BagDB split.

    Calls Guardrails on each frame to compute SCR/AMP/RAFT,
    and optionally collects detection and forecast metrics.
    """

    def __init__(self, guardrails_critic=None):
        self.critic = guardrails_critic

    def evaluate_scene(
        self,
        bag,
        predicted_trajectories: Optional[List[np.ndarray]] = None,
        gt_trajectories: Optional[List[np.ndarray]] = None,
    ) -> SceneResult:
        """Evaluate one Bag and return a SceneResult."""
        n_frames = bag.n_frames
        autonomous_frames = 0
        intervention_count = 0
        guardrails_violations = 0

        for frame in bag.iter_frames():
            objects = frame.annotations
            # Simulate ego trajectory (straight-line stub if no planner)
            ego_traj = np.column_stack([
                np.linspace(0, 20, 12),
                np.zeros(12),
            ])

            if self.critic:
                nearby = [
                    {
                        "position": a["translation"][:2],
                        "velocity": a["velocity"][:2],
                        "size": a["size"][:2],
                    }
                    for a in objects
                ]
                decision = self.critic.evaluate(
                    ego_traj, nearby, ego_speed=15.0
                )
                if decision.is_safe:
                    autonomous_frames += 1
                else:
                    guardrails_violations += 1
                    if decision.decision.value == "fallback":
                        intervention_count += 1
            else:
                autonomous_frames += 1

        guardrails_pass = guardrails_violations == 0

        # Forecasting metrics (stub — filled when forecasting model runs)
        minADE = None
        if predicted_trajectories and gt_trajectories:
            minADE = self._compute_minADE(predicted_trajectories, gt_trajectories)

        return SceneResult(
            bag_id=bag.bag_id,
            scene_name=bag.scene_name,
            n_frames=n_frames,
            autonomous_frames=autonomous_frames,
            guardrails_pass=guardrails_pass,
            intervention_count=intervention_count,
            minADE=minADE,
        )

    def evaluate_split(self, db, split: str = "val") -> EvalReport:
        results = []
        bags = list(db.iter_bags(split=split))
        print(f"[Evaluator] Evaluating {len(bags)} bags in '{split}' split...")
        for bag in bags:
            result = self.evaluate_scene(bag)
            results.append(result)
        report = EvalReport(results)
        report.print_report()
        return report

    @staticmethod
    def _compute_minADE(
        predictions: List[np.ndarray],
        ground_truths: List[np.ndarray],
    ) -> float:
        """
        minADE — minimum Average Displacement Error over K modes.
        Standard metric for trajectory forecasting.
        """
        ades = []
        for pred, gt in zip(predictions, ground_truths):
            if pred.ndim == 3:  # (K, T, 2) multi-modal
                mode_ades = [np.mean(np.linalg.norm(pred[k] - gt, axis=1))
                             for k in range(pred.shape[0])]
                ades.append(min(mode_ades))
            else:  # (T, 2) single mode
                ades.append(float(np.mean(np.linalg.norm(pred - gt, axis=1))))
        return float(np.mean(ades))
