"""
BagDB — mirrors PlusAI's internal bagdb.
Wraps nuScenes scenes as 'bags', each containing
synchronized camera, LiDAR, radar, GPS/IMU frames.

PlusAI terminology mapping:
  nuScenes scene  →  Bag
  nuScenes sample →  Frame
  LIDAR_TOP       →  primary_lidar
  CAM_FRONT etc.  →  cameras dict
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.splits import create_splits_scenes
    from pyquaternion import Quaternion

    NUSCENES_AVAILABLE = True
except ImportError:
    NUSCENES_AVAILABLE = False
    print("[BagDB] nuscenes-devkit not installed. Running in stub mode.")


CAM_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


@dataclass
class CameraData:
    channel: str
    filepath: str
    intrinsic: np.ndarray       # (3, 3)
    rotation: np.ndarray        # (4,) quaternion
    translation: np.ndarray     # (3,)
    timestamp: float


@dataclass
class Frame:
    """
    One synchronized multi-sensor timestep.
    Analogous to a single ROS message bundle in PlusAI's real bagdb.
    """
    token: str
    timestamp: float                        # UNIX seconds
    cameras: Dict[str, CameraData]
    lidar_points: Optional[np.ndarray]      # (N, 4): x y z intensity
    radar_points: Optional[np.ndarray]      # (M, 18): nuScenes radar format
    ego_pose: np.ndarray                    # (4, 4) SE3 world←ego
    annotations: List[dict]                 # 3D bounding boxes in global frame

    @property
    def n_objects(self) -> int:
        return len(self.annotations)

    def get_objects_by_category(self, category: str) -> List[dict]:
        return [a for a in self.annotations if category in a["category"]]


@dataclass
class Bag:
    """
    A Bag = one nuScenes scene (~20 seconds of highway driving).
    In PlusAI's real stack, each bag corresponds to one ROS bag file
    from a test truck run.
    """
    bag_id: str
    scene_name: str
    location: str           # e.g. 'singapore-onenorth', 'boston-seaport'
    description: str
    frames: List[Frame] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def total_objects(self) -> int:
        return sum(f.n_objects for f in self.frames)

    def iter_frames(self) -> Iterator[Frame]:
        yield from self.frames

    def __repr__(self) -> str:
        return (
            f"Bag(id={self.bag_id[:8]}..., scene={self.scene_name}, "
            f"frames={self.n_frames}, loc={self.location}, "
            f"dur={self.duration_seconds:.1f}s)"
        )


class BagDB:
    """
    BagDB — primary data store for AutonomyVision.

    Mirrors PlusAI's internal bag database. Each entry is a Bag (scene)
    containing time-synchronized Frame objects across all sensors.

    Usage:
        db = BagDB(dataroot='./data/nuscenes', version='v1.0-mini')
        for bag in db.iter_bags(split='val'):
            for frame in bag.iter_frames():
                lidar = frame.lidar_points   # (N, 4)
                cameras = frame.cameras      # dict of CameraData
                boxes = frame.annotations    # list of 3D boxes
    """

    def __init__(self, dataroot: str, version: str = "v1.0-mini"):
        self.dataroot = Path(dataroot)
        self.version = version
        self._nusc: Optional[NuScenes] = None
        self._bags: Dict[str, Bag] = {}

        if NUSCENES_AVAILABLE and self.dataroot.exists():
            self._load()
        else:
            print(
                f"[BagDB] Data not found at {self.dataroot}. "
                "Populate ./data/nuscenes with nuScenes mini split to load real bags."
            )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        print(f"[BagDB] Loading {self.version} from {self.dataroot} ...")
        self._nusc = NuScenes(
            version=self.version, dataroot=str(self.dataroot), verbose=False
        )
        for scene in self._nusc.scene:
            bag = self._scene_to_bag(scene)
            self._bags[bag.bag_id] = bag
        print(f"[BagDB] Loaded {len(self._bags)} bags.")

    def _scene_to_bag(self, scene: dict) -> Bag:
        log = self._nusc.get("log", scene["log_token"])
        bag = Bag(
            bag_id=scene["token"],
            scene_name=scene["name"],
            location=log["location"],
            description=scene["description"],
            metadata={
                "nbr_samples": scene["nbr_samples"],
                "log_file": log["logfile"],
            },
        )
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = self._nusc.get("sample", sample_token)
            bag.frames.append(self._sample_to_frame(sample))
            sample_token = sample["next"]
        return bag

    def _sample_to_frame(self, sample: dict) -> Frame:
        # Cameras
        cameras: Dict[str, CameraData] = {}
        for ch in CAM_CHANNELS:
            if ch not in sample["data"]:
                continue
            sd = self._nusc.get("sample_data", sample["data"][ch])
            cs = self._nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            cameras[ch] = CameraData(
                channel=ch,
                filepath=str(self.dataroot / sd["filename"]),
                intrinsic=np.array(cs["camera_intrinsic"]),
                rotation=np.array(cs["rotation"]),
                translation=np.array(cs["translation"]),
                timestamp=sd["timestamp"] / 1e6,
            )

        # LiDAR
        lidar_points = None
        if "LIDAR_TOP" in sample["data"]:
            sd = self._nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            pc = LidarPointCloud.from_file(str(self.dataroot / sd["filename"]))
            lidar_points = pc.points.T  # (N, 4)

        # Ego pose
        ego_pose = np.eye(4)
        if "LIDAR_TOP" in sample["data"]:
            sd = self._nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            ep = self._nusc.get("ego_pose", sd["ego_pose_token"])
            R = Quaternion(ep["rotation"]).rotation_matrix
            ego_pose[:3, :3] = R
            ego_pose[:3, 3] = np.array(ep["translation"])

        # Annotations
        annotations = []
        for ann_token in sample["anns"]:
            ann = self._nusc.get("sample_annotation", ann_token)
            try:
                vel = self._nusc.box_velocity(ann_token).tolist()
            except Exception:
                vel = [0.0, 0.0, 0.0]
            annotations.append({
                "token": ann["token"],
                "category": ann["category_name"],
                "translation": ann["translation"],
                "size": ann["size"],           # [w, l, h]
                "rotation": ann["rotation"],   # quaternion
                "velocity": vel,
                "num_lidar_pts": ann.get("num_lidar_pts", 0),
            })

        return Frame(
            token=sample["token"],
            timestamp=sample["timestamp"] / 1e6,
            cameras=cameras,
            lidar_points=lidar_points,
            radar_points=None,
            ego_pose=ego_pose,
            annotations=annotations,
        )

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    def get_bag(self, bag_id: str) -> Optional[Bag]:
        return self._bags.get(bag_id)

    def iter_bags(self, split: Optional[str] = None) -> Iterator[Bag]:
        if split and NUSCENES_AVAILABLE and self._nusc:
            splits = create_splits_scenes()
            allowed = set(splits.get(split, []))
            for bag in self._bags.values():
                if bag.scene_name in allowed:
                    yield bag
        else:
            yield from self._bags.values()

    @property
    def n_bags(self) -> int:
        return len(self._bags)

    def summary(self) -> dict:
        bags = list(self._bags.values())
        return {
            "n_bags": len(bags),
            "total_frames": sum(b.n_frames for b in bags),
            "total_objects": sum(b.total_objects for b in bags),
            "locations": list({b.location for b in bags}),
        }

    def __repr__(self) -> str:
        return f"BagDB(version={self.version}, n_bags={self.n_bags})"
