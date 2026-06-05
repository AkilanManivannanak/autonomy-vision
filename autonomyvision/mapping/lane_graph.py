"""
Mapping — HD map lane graph representation.

PlusAI's mapping & localisation work centres on HD maps with lane-level geometry.
This module defines a lightweight lane-graph structure and a renderer-friendly
export. It is dataset-agnostic by design: nuScenes map-expansion polylines OR
Argoverse 2 vector-map lanes can both be loaded into the same `LaneGraph`, which
is what lets the dashboard render true curved lane boundaries.

This is the integration point for Argoverse 2 (see argoverse_map_loader()).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math


@dataclass
class Lane:
    lane_id: str
    centerline: List[Tuple[float, float]]      # (x, y) in ego-relative metres
    left_boundary: List[Tuple[float, float]]
    right_boundary: List[Tuple[float, float]]
    is_intersection: bool = False
    successors: List[str] = field(default_factory=list)
    predecessors: List[str] = field(default_factory=list)


@dataclass
class Crosswalk:
    polygon: List[Tuple[float, float]]


class LaneGraph:
    """A collection of lanes + crosswalks in ego-relative coordinates."""

    def __init__(self):
        self.lanes: Dict[str, Lane] = {}
        self.crosswalks: List[Crosswalk] = []

    def add_lane(self, lane: Lane):
        self.lanes[lane.lane_id] = lane

    def add_crosswalk(self, cw: Crosswalk):
        self.crosswalks.append(cw)

    def to_render_dict(self, x_range=(-50, 50), y_range=(-50, 50)) -> dict:
        """
        Export lanes normalised to [0,1] BEV coords for the dashboard canvas.
        Matches the same coordinate convention as the LiDAR BEV points.
        """
        rw = x_range[1] - x_range[0]
        rh = y_range[1] - y_range[0]

        def norm(pt):
            return [
                round((pt[0] - x_range[0]) / rw, 4),
                round((pt[1] - y_range[0]) / rh, 4),
            ]

        lanes_out = []
        for lane in self.lanes.values():
            lanes_out.append({
                "lane_id": lane.lane_id,
                "centerline": [norm(p) for p in lane.centerline],
                "left": [norm(p) for p in lane.left_boundary],
                "right": [norm(p) for p in lane.right_boundary],
                "is_intersection": lane.is_intersection,
            })
        return {
            "lanes": lanes_out,
            "crosswalks": [[norm(p) for p in cw.polygon] for cw in self.crosswalks],
            "n_lanes": len(self.lanes),
        }


def synthetic_straight_lanes(n_lanes: int = 3, lane_width: float = 3.5, length: float = 50.0) -> LaneGraph:
    """
    Generate a simple straight multi-lane road for demo / fallback when no HD map
    is available. Used so the dashboard always has lane geometry to render.
    """
    g = LaneGraph()
    half = (n_lanes - 1) / 2
    for i in range(n_lanes):
        offset = (i - half) * lane_width
        steps = 25
        centerline = [(offset, -length / 2 + length * s / steps) for s in range(steps + 1)]
        left = [(offset - lane_width / 2, y) for _, y in centerline]
        right = [(offset + lane_width / 2, y) for _, y in centerline]
        g.add_lane(Lane(
            lane_id=f"lane_{i}",
            centerline=centerline,
            left_boundary=left,
            right_boundary=right,
        ))
    return g


def argoverse_map_loader(scenario_dir: str) -> Optional[LaneGraph]:
    """
    Load an Argoverse 2 vector map into a LaneGraph.

    Requires `av2` (pip install av2) and a downloaded AV2 motion-forecasting
    scenario directory. Returns None gracefully if av2 isn't installed or the
    path doesn't exist, so the rest of the system keeps working on nuScenes.

    This is the integration point that upgrades the dashboard from synthetic
    straight lanes to real curved HD-map lanes.
    """
    try:
        from pathlib import Path
        from av2.map.map_api import ArgoverseStaticMap  # type: ignore
    except ImportError:
        print("[mapping] av2 not installed — run `pip install av2` to enable Argoverse maps")
        return None

    try:
        from pathlib import Path
        sdir = Path(scenario_dir)
        map_files = list(sdir.glob("log_map_archive_*.json"))
        if not map_files:
            print(f"[mapping] no map archive found in {scenario_dir}")
            return None
        static_map = ArgoverseStaticMap.from_json(map_files[0])

        g = LaneGraph()
        for lane_id, seg in static_map.vector_lane_segments.items():
            cl = [(p.x, p.y) for p in static_map.get_lane_segment_centerline(lane_id)]
            left = [(p.x, p.y) for p in seg.left_lane_boundary.waypoints]
            right = [(p.x, p.y) for p in seg.right_lane_boundary.waypoints]
            g.add_lane(Lane(
                lane_id=str(lane_id),
                centerline=cl,
                left_boundary=left,
                right_boundary=right,
                is_intersection=seg.is_intersection,
            ))
        print(f"[mapping] loaded {len(g.lanes)} Argoverse lanes from {scenario_dir}")
        return g
    except Exception as e:
        print(f"[mapping] Argoverse load failed: {e}")
        return None


if __name__ == "__main__":
    g = synthetic_straight_lanes(n_lanes=3)
    r = g.to_render_dict()
    print(f"Synthetic road: {r['n_lanes']} lanes, {len(r['lanes'][0]['centerline'])} points each")
    print(f"First lane centerline (normalised): {r['lanes'][0]['centerline'][:2]} ...")
