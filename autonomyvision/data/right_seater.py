"""
RightSeaterLog — mirrors PlusAI's internal 'right-seater logs'.

In PlusAI's real truck testing, a 'right-seater' is the safety driver
who sits in the passenger seat during autonomous operation and logs
observations, interventions, and edge cases in real time.

This module generates synthetic right-seater logs from nuScenes scenes
and feeds them into the RAG chatbot — so the system can answer questions
like "What did the right-seater observe in construction zones?"
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


# Realistic log templates per scenario type
# Used to generate synthetic but plausible right-seater notes
LOG_TEMPLATES: Dict[str, List[str]] = {
    "normal": [
        "Normal highway cruise. System maintained lane center within ±15 cm. No interventions.",
        "Smooth following behaviour at 65 mph. Gap to lead vehicle held at ~50m. No flags.",
        "Lane change executed cleanly. Mirror check via CAM_BACK confirmed clearance. No action required.",
        "Traffic flow light. AMP 100% for this segment. SCR pass.",
        "Merge onto I-35 handled autonomously. Speed matched to traffic within 2 seconds.",
    ],
    "construction_zone": [
        "Construction zone ahead. Cones displaced the right lane marking. System slowed to 45 mph. Reasoning layer flagged 'construction_zone'. Monitored but no intervention.",
        "Temporary barrier at mile marker 42. System detected object at 80m and initiated lane shift. Safe clearance maintained.",
        "Work crew visible at shoulder. System issued caution deceleration. Right-seater confirmed safe passage. Note: cone pattern non-standard.",
        "Construction zone: intermittent lane markings over 0.3 miles. Guardrails active, trajectory conservative. No intervention needed.",
        "Temporary speed limit sign: 35 mph. Speed compliance achieved within 4 seconds of sign detection. Right-seater verified.",
    ],
    "emergency_vehicle": [
        "Emergency vehicle (ambulance) approaching from rear at ~80 mph. System detected siren audio + lidar return. Initiated right shoulder pull. Intervention: none — fully autonomous response.",
        "Police cruiser stationary on shoulder with lights active. System decelerated to 45 mph and merged left. Correct behaviour. No intervention.",
        "Fire engine crossing at intersection ahead. System held at stop line until clear. Right-seater observed no safety concern.",
        "Emergency vehicle encountered. Reasoning layer tagged 'emergency_vehicle'. System response: yield right, reduce speed. Time to response: 1.2s from detection.",
    ],
    "slow_vehicle_ahead": [
        "Lead vehicle decelerating from 65 to 30 mph in construction zone. System matched decel profile smoothly. Following distance maintained at 25m.",
        "Wide-load truck travelling at 35 mph. System maintained 60m gap and prepared lane change query. Right-seater approved pass manoeuvre.",
        "Heavy tanker truck in right lane, 40 mph. System autonomously overtook in left lane. Clearance 3m lateral. No intervention.",
        "Slow RV at 48 mph. System patience appropriate — held gap 45m for 2.1 miles before safe overtake window. Guardrails: pass.",
    ],
    "night_driving": [
        "Night segment: headlight range ~80m. System adapted speed to maintain 3s TTC. No intervention. Note: reflective marker detection excellent.",
        "Night driving through unlit section. System used radar-primary mode. Lane tracking stable despite missing visible markings.",
        "Rain + night: visibility reduced. System reduced speed to 55 mph. Guardrails adjusted following distance to 60m. Conservative but appropriate.",
        "Night highway: oncoming high-beams caused temporary camera saturation. LiDAR maintained lane tracking. No intervention. Duration: 0.8s.",
    ],
    "high_density": [
        "Dense urban-adjacent traffic. 18 objects tracked simultaneously. System latency nominal. No intervention.",
        "Rush hour segment: stop-and-go at 15 mph. System smooth in ACC mode. 12 cut-ins detected; 12 handled autonomously.",
        "High density: 3 concurrent lane changes by other vehicles. System held lane and adjusted speed. Right-seater alert but no intervention.",
    ],
}


@dataclass
class RightSeaterEntry:
    """
    One right-seater log entry for a single scene/bag.
    Mirrors the format of PlusAI's internal right-seater log database.
    """
    entry_id: str
    bag_id: str
    scene_name: str
    scene_type: str
    timestamp_utc: str
    driver_id: str                          # anonymised, e.g. "RS-07"
    location: str
    observation: str                        # the main log text
    intervention: bool = False
    intervention_reason: Optional[str] = None
    severity: str = "none"                 # none / low / medium / high
    tags: List[str] = field(default_factory=list)
    odometer_miles: float = 0.0

    def to_rag_document(self) -> str:
        intervention_str = (
            f"INTERVENTION REQUIRED — reason: {self.intervention_reason}."
            if self.intervention
            else "No intervention."
        )
        return (
            f"Right-seater log [{self.entry_id}] — {self.timestamp_utc}. "
            f"Driver {self.driver_id} at {self.location} "
            f"(scene: {self.scene_name}, type: {self.scene_type}). "
            f"Observation: {self.observation} "
            f"{intervention_str} "
            f"Severity: {self.severity}. "
            f"Tags: {', '.join(self.tags) if self.tags else 'none'}."
        )


class RightSeaterLog:
    """
    RightSeaterLog — stores synthetic right-seater observations.

    Generated from PlusScene metadata, then fed into the RAG pipeline
    to answer questions like:
      "How many interventions happened in construction zones?"
      "What did the right-seater observe during night driving?"

    Usage:
        rsl = RightSeaterLog(persist_dir='./data/right_seater_logs')
        rsl.generate_from_pluscene(pluscene)
        docs = rsl.to_rag_documents()
    """

    DRIVER_IDS = ["RS-03", "RS-07", "RS-11", "RS-14", "RS-19", "RS-22"]

    def __init__(self, persist_dir: str = "./data/right_seater_logs"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[str, RightSeaterEntry] = {}
        self._load_persisted()

    def _load_persisted(self) -> None:
        for fp in self.persist_dir.glob("*.json"):
            with open(fp) as f:
                data = json.load(f)
            entry = RightSeaterEntry(**data)
            self._entries[entry.entry_id] = entry

    def _persist(self, entry: RightSeaterEntry) -> None:
        fp = self.persist_dir / f"{entry.entry_id}.json"
        with open(fp, "w") as f:
            json.dump(asdict(entry), f, indent=2)

    def generate_from_pluscene(self, pluscene, seed: int = 42) -> None:
        """
        Generate one synthetic right-seater entry per scene.
        Templates are realistic enough for RAG demo purposes.
        """
        random.seed(seed)
        print(f"[RightSeaterLog] Generating entries for {pluscene.n_entries} scenes...")

        for entry in pluscene._entries.values():
            rs_entry = self._generate_entry(entry)
            self._entries[rs_entry.entry_id] = rs_entry
            self._persist(rs_entry)

        print(f"[RightSeaterLog] Generated {len(self._entries)} log entries.")

    def _generate_entry(self, scene_entry) -> RightSeaterEntry:
        """Synthesise a plausible right-seater log from a PlusScene entry."""
        scene_type = scene_entry.scene_type
        secondary = scene_entry.secondary_tags

        # Pick template pool — prefer secondary tags for more detail
        pool = LOG_TEMPLATES.get(scene_type, LOG_TEMPLATES["normal"])
        for tag in secondary:
            if tag in LOG_TEMPLATES:
                pool = LOG_TEMPLATES[tag]
                break

        observation = random.choice(pool)

        # Occasionally generate an intervention (realistic ~5% rate)
        intervention = random.random() < 0.05
        intervention_reason = None
        severity = "none"
        if intervention:
            intervention_reason = random.choice([
                "System requested remote assistance — ambiguous merge scenario",
                "Right-seater took control — unexpected debris on road",
                "Intervention: GPS signal degraded, system requested human backup",
                "Manual override — road works not in HD map",
            ])
            severity = random.choice(["low", "medium"])

        # Simulate a realistic timestamp
        base_ts = datetime(2025, 6, 1, 8, 0, 0)
        delta_hours = random.uniform(0, 2000)
        ts = datetime.fromtimestamp(base_ts.timestamp() + delta_hours * 3600)

        tags = list(secondary)
        if intervention:
            tags.append("intervention")
        if scene_type != "normal":
            tags.append(scene_type)

        return RightSeaterEntry(
            entry_id=f"RSL-{scene_entry.bag_id[:8]}",
            bag_id=scene_entry.bag_id,
            scene_name=scene_entry.scene_name,
            scene_type=scene_type,
            timestamp_utc=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            driver_id=random.choice(self.DRIVER_IDS),
            location=scene_entry.location,
            observation=observation,
            intervention=intervention,
            intervention_reason=intervention_reason,
            severity=severity,
            tags=tags,
            odometer_miles=round(random.uniform(1000, 50000), 1),
        )

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    def get(self, entry_id: str) -> Optional[RightSeaterEntry]:
        return self._entries.get(entry_id)

    def get_by_bag(self, bag_id: str) -> Optional[RightSeaterEntry]:
        for e in self._entries.values():
            if e.bag_id == bag_id:
                return e
        return None

    def get_by_scene_type(self, scene_type: str) -> List[RightSeaterEntry]:
        return [e for e in self._entries.values() if e.scene_type == scene_type]

    def get_interventions(self) -> List[RightSeaterEntry]:
        return [e for e in self._entries.values() if e.intervention]

    def to_rag_documents(self) -> List[str]:
        return [e.to_rag_document() for e in self._entries.values()]

    def intervention_rate(self) -> float:
        if not self._entries:
            return 0.0
        return len(self.get_interventions()) / len(self._entries)

    def stats(self) -> dict:
        entries = list(self._entries.values())
        return {
            "total_entries": len(entries),
            "total_interventions": len(self.get_interventions()),
            "intervention_rate_pct": round(self.intervention_rate() * 100, 2),
            "scene_types": list({e.scene_type for e in entries}),
            "drivers": list({e.driver_id for e in entries}),
        }

    @property
    def n_entries(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return (
            f"RightSeaterLog(n_entries={self.n_entries}, "
            f"interventions={len(self.get_interventions())})"
        )
