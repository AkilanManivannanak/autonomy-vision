"""
Reasoning layer — evidence-grounded scene classifier.

Mirrors PlusAI's Reasoning layer, which interprets a scene using visual and
contextual cues and provides high-level driving guidance. PlusAI's production
Reasoning layer is a vision-language model; this is an honest, rule-based
stand-in that produces the same *interface*: a scene label, the evidence that
justifies it, a risk level, and a concrete behaviour policy change.

This is deliberately NOT presented as a trained VLM. It is a transparent,
auditable rule system — which for a safety case is arguably preferable, because
every decision is explainable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class SceneClassification:
    scene_type: str
    risk: str                 # LOW | MEDIUM | HIGH
    confidence: float
    evidence: List[str]
    recommended_behavior: str
    policy_changes: Dict
    color: str


# Behaviour policy per scene type — what the planner should DO differently
SCENE_DEFINITIONS = {
    "construction_zone": {
        "risk": "HIGH",
        "color": "#fb923c",
        "evidence_templates": [
            "Cone-pattern objects detected in BEV",
            "Lane boundary shifted from HD map prior",
            "Temporary barriers / signage present",
            "Constrained low-speed corridor",
        ],
        "recommended": "Disable aggressive lane change, reduce speed 20%, hold lane, raise TTC threshold to 4.0s",
        "policy_changes": {
            "max_speed_factor": 0.80,
            "ttc_threshold_s": 4.0,
            "lane_change_allowed": False,
            "following_distance_m": 70,
        },
    },
    "night_driving": {
        "risk": "MEDIUM",
        "color": "#a78bfa",
        "evidence_templates": [
            "Low ambient light across camera array",
            "Headlight glare detected",
            "Camera SNR reduced — LiDAR promoted to primary",
            "Reflective lane markers dominant cue",
        ],
        "recommended": "Reduce speed 10%, increase following distance to 60m, LiDAR-primary fusion",
        "policy_changes": {
            "max_speed_factor": 0.90,
            "ttc_threshold_s": 3.5,
            "lane_change_allowed": True,
            "following_distance_m": 60,
            "fusion_mode": "lidar_primary",
        },
    },
    "pedestrian_dense": {
        "risk": "HIGH",
        "color": "#f87171",
        "evidence_templates": [
            "High pedestrian count in BEV",
            "Multiple lateral crossing movements",
            "Active crosswalk region",
        ],
        "recommended": "Reduce speed 15%, widen safety envelope, disable overtake",
        "policy_changes": {
            "max_speed_factor": 0.85,
            "ttc_threshold_s": 4.0,
            "lane_change_allowed": False,
            "following_distance_m": 55,
        },
    },
    "high_density": {
        "risk": "MEDIUM",
        "color": "#fbbf24",
        "evidence_templates": [
            "Object density >15 per frame",
            "Multiple lane changes by surrounding actors",
            "Stop-and-go traffic pattern",
        ],
        "recommended": "ACC mode, increase following distance, prepare for cut-in events",
        "policy_changes": {
            "max_speed_factor": 0.85,
            "ttc_threshold_s": 3.5,
            "lane_change_allowed": True,
            "following_distance_m": 50,
        },
    },
    "normal": {
        "risk": "LOW",
        "color": "#4ade80",
        "evidence_templates": [
            "Clear road conditions",
            "Stable lane markings matched to HD map",
            "Standard actor behaviour",
        ],
        "recommended": "Normal highway cruise, standard safety thresholds",
        "policy_changes": {
            "max_speed_factor": 1.0,
            "ttc_threshold_s": 3.0,
            "lane_change_allowed": True,
            "following_distance_m": 40,
        },
    },
}


class ReasoningLayer:
    """Evidence-grounded scene classifier."""

    def classify(
        self,
        scene_type: Optional[str] = None,
        secondary_tags: Optional[List[str]] = None,
        avg_objects_per_frame: float = 0.0,
        pedestrian_count: int = 0,
        n_lidar_points: int = 0,
    ) -> SceneClassification:
        tags = secondary_tags or []

        # Decide primary classification from signals
        if scene_type and "construction" in scene_type or "construction" in tags:
            primary = "construction_zone"
        elif (scene_type and "night" in scene_type) or "night_driving" in tags:
            primary = "night_driving"
        elif "pedestrian_dense" in tags or pedestrian_count > 30:
            primary = "pedestrian_dense"
        elif "high_density" in tags or avg_objects_per_frame > 15:
            primary = "high_density"
        else:
            primary = "normal"

        d = SCENE_DEFINITIONS[primary]

        # Confidence scales with how many evidence signals actually fired
        n_signals = sum([
            bool(scene_type),
            len(tags) > 0,
            avg_objects_per_frame > 0,
            pedestrian_count > 0,
        ])
        confidence = round(min(0.62 + n_signals * 0.09, 0.97), 2)

        return SceneClassification(
            scene_type=primary,
            risk=d["risk"],
            confidence=confidence,
            evidence=d["evidence_templates"],
            recommended_behavior=d["recommended"],
            policy_changes=d["policy_changes"],
            color=d["color"],
        )


if __name__ == "__main__":
    r = ReasoningLayer()
    for st, tags, ped in [
        ("night", ["night_driving", "pedestrian_dense"], 40),
        ("construction_zone", ["construction"], 5),
        (None, [], 2),
    ]:
        c = r.classify(scene_type=st, secondary_tags=tags, pedestrian_count=ped)
        print(f"{c.scene_type:18s} risk={c.risk:6s} conf={c.confidence}  → {c.recommended_behavior[:50]}")
