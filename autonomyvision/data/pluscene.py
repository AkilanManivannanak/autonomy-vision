"""
PlusScene — mirrors PlusAI's internal 'pluscene' database.

In PlusAI's real stack, pluscene stores structured scene-level metadata:
  - scene classification (normal / construction / night / emergency)
  - object density stats
  - road topology
  - test result annotations (pass/fail/intervention)

This module generates and stores that metadata from nuScenes bags.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


SCENE_TYPES = [
    "normal",
    "construction_zone",
    "emergency_vehicle",
    "slow_vehicle_ahead",
    "night_driving",
    "lane_change",
    "pedestrian_dense",
    "highway_merge",
]


@dataclass
class SceneEntry:
    """
    Structured metadata for one scene (bag).
    Mirrors a row in PlusAI's pluscene table.
    """
    bag_id: str
    scene_name: str
    location: str
    scene_type: str                     # primary classification
    secondary_tags: List[str] = field(default_factory=list)

    # Sensor statistics
    n_frames: int = 0
    duration_seconds: float = 0.0
    total_objects: int = 0
    avg_objects_per_frame: float = 0.0

    # Object category breakdown
    vehicle_count: int = 0
    pedestrian_count: int = 0
    cyclist_count: int = 0
    truck_count: int = 0

    # Test result fields (filled by evaluation pipeline)
    scr_pass: Optional[bool] = None         # Safety Case Readiness pass/fail
    amp_frames: Optional[int] = None        # autonomous frames
    intervention_count: int = 0
    notes: str = ""

    def to_rag_document(self) -> str:
        """
        Serialise to natural language for RAG ingestion.
        The RAG chatbot will answer questions using these documents.
        """
        tags = ", ".join(self.secondary_tags) if self.secondary_tags else "none"
        result = "passed" if self.scr_pass else ("failed" if self.scr_pass is False else "not evaluated")
        return (
            f"Scene '{self.scene_name}' (bag_id: {self.bag_id[:8]}) "
            f"recorded at {self.location}. "
            f"Primary type: {self.scene_type}. Additional tags: {tags}. "
            f"Duration: {self.duration_seconds:.1f}s over {self.n_frames} frames. "
            f"Objects detected: {self.total_objects} total "
            f"({self.vehicle_count} vehicles, {self.pedestrian_count} pedestrians, "
            f"{self.cyclist_count} cyclists, {self.truck_count} trucks). "
            f"Average {self.avg_objects_per_frame:.1f} objects/frame. "
            f"Safety case result: {result}. "
            f"Interventions: {self.intervention_count}. "
            f"Notes: {self.notes if self.notes else 'none'}."
        )


class PlusScene:
    """
    PlusScene — scene-level metadata store.

    Populated automatically from BagDB, then enriched by the
    evaluation pipeline with SCR/AMP/RAFT results.

    Usage:
        ps = PlusScene(persist_dir='./data/pluscene')
        ps.ingest_from_bagdb(db)
        entry = ps.get(bag_id)
        docs = ps.to_rag_documents()   # feed to RAG pipeline
    """

    def __init__(self, persist_dir: str = "./data/pluscene"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[str, SceneEntry] = {}
        self._load_persisted()

    def _load_persisted(self) -> None:
        for fp in self.persist_dir.glob("*.json"):
            with open(fp) as f:
                data = json.load(f)
            entry = SceneEntry(**data)
            self._entries[entry.bag_id] = entry

    def _persist(self, entry: SceneEntry) -> None:
        fp = self.persist_dir / f"{entry.bag_id}.json"
        with open(fp, "w") as f:
            json.dump(asdict(entry), f, indent=2)

    def ingest_from_bagdb(self, db) -> None:
        """Build PlusScene entries from a BagDB instance."""
        from .bagdb import Bag

        print(f"[PlusScene] Ingesting {db.n_bags} bags...")
        for bag in db.iter_bags():
            entry = self._bag_to_entry(bag)
            self._entries[bag.bag_id] = entry
            self._persist(entry)
        print(f"[PlusScene] Stored {len(self._entries)} scene entries.")

    def _bag_to_entry(self, bag) -> SceneEntry:
        """Derive metadata from a Bag — mirrors PlusAI's auto-labelling pipeline."""
        vehicle_count = 0
        pedestrian_count = 0
        cyclist_count = 0
        truck_count = 0

        for frame in bag.iter_frames():
            for ann in frame.annotations:
                cat = ann["category"].lower()
                if "vehicle" in cat or "car" in cat or "bus" in cat:
                    vehicle_count += 1
                if "pedestrian" in cat or "person" in cat:
                    pedestrian_count += 1
                if "bicycle" in cat or "cyclist" in cat or "motorcycle" in cat:
                    cyclist_count += 1
                if "truck" in cat or "trailer" in cat:
                    truck_count += 1

        total_objects = vehicle_count + pedestrian_count + cyclist_count + truck_count
        avg_obj = total_objects / max(bag.n_frames, 1)

        # Classify scene type from description and stats
        desc_lower = bag.description.lower()
        scene_type = "normal"
        tags = []
        if "construction" in desc_lower or "cone" in desc_lower:
            scene_type = "construction_zone"
            tags.append("construction")
        if pedestrian_count > 20:
            tags.append("pedestrian_dense")
        if avg_obj > 15:
            tags.append("high_density")
        if "night" in desc_lower or "dark" in desc_lower:
            tags.append("night_driving")
            if scene_type == "normal":
                scene_type = "night_driving"

        return SceneEntry(
            bag_id=bag.bag_id,
            scene_name=bag.scene_name,
            location=bag.location,
            scene_type=scene_type,
            secondary_tags=tags,
            n_frames=bag.n_frames,
            duration_seconds=bag.duration_seconds,
            total_objects=total_objects,
            avg_objects_per_frame=round(avg_obj, 2),
            vehicle_count=vehicle_count,
            pedestrian_count=pedestrian_count,
            cyclist_count=cyclist_count,
            truck_count=truck_count,
        )

    # ------------------------------------------------------------------
    # Access & update
    # ------------------------------------------------------------------

    def get(self, bag_id: str) -> Optional[SceneEntry]:
        return self._entries.get(bag_id)

    def update_evaluation(
        self,
        bag_id: str,
        scr_pass: bool,
        amp_frames: int,
        intervention_count: int,
        notes: str = "",
    ) -> None:
        """Called by the evaluation pipeline to update test results."""
        entry = self._entries.get(bag_id)
        if entry:
            entry.scr_pass = scr_pass
            entry.amp_frames = amp_frames
            entry.intervention_count = intervention_count
            entry.notes = notes
            self._persist(entry)

    def to_rag_documents(self) -> List[str]:
        """Return all entries as natural language docs for RAG ingestion."""
        return [e.to_rag_document() for e in self._entries.values()]

    def scene_type_breakdown(self) -> Dict[str, int]:
        breakdown: Dict[str, int] = {}
        for e in self._entries.values():
            breakdown[e.scene_type] = breakdown.get(e.scene_type, 0) + 1
        return breakdown

    @property
    def n_entries(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"PlusScene(n_entries={self.n_entries}, persist_dir={self.persist_dir})"
