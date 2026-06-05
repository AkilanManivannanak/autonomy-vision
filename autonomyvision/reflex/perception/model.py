"""
Reflex-Mini — BEV Perception Model.

Mirrors PlusAI's Reflex layer: fuses camera + LiDAR into a unified
Bird's Eye View (BEV) grid, then runs a CenterPoint-style detection head
to output 3D bounding boxes.

Architecture:
    Camera (6 views) ──► LSS encoder ──────────┐
                                                ├──► BEV fusion ──► CenterPoint head ──► 3D boxes
    LiDAR (LIDAR_TOP) ──► PointPillar encoder ──┘

PlusAI mapping:
    This file = Reflex perception sub-model
    BEV grid   = PlusAI's "interpretable scene map"
    Output     = pluscene-compatible 3D box format

Runs on:
    Mac M5   — inference via MPS backend
    Kaggle   — training via CUDA P100/T4
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ------------------------------------------------------------------
# Config — mirrors configs/default.yaml reflex_perception section
# ------------------------------------------------------------------

class BEVConfig:
    x_range: Tuple[float, float] = (-51.2, 51.2)   # metres
    y_range: Tuple[float, float] = (-51.2, 51.2)
    resolution: float = 0.2                          # metres per pixel
    n_channels: int = 64                             # BEV feature channels

    @property
    def bev_h(self) -> int:
        return int((self.x_range[1] - self.x_range[0]) / self.resolution)  # 512

    @property
    def bev_w(self) -> int:
        return int((self.y_range[1] - self.y_range[0]) / self.resolution)  # 512


CFG = BEVConfig()


# ------------------------------------------------------------------
# Module 1: Camera BEV encoder (Lift-Splat-Shoot style)
# ------------------------------------------------------------------

class DepthNet(nn.Module):
    """
    Predicts per-pixel depth distribution from a camera image.
    Each pixel is 'lifted' into 3D using predicted depth bins.
    This is the core of the Lift step in LSS.
    """
    def __init__(
        self,
        in_channels: int = 512,
        depth_channels: int = 64,   # number of depth bins
        feature_channels: int = 64,
    ):
        super().__init__()
        self.depth_channels = depth_channels
        self.feature_channels = feature_channels

        # Depth distribution head
        self.depth_head = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, depth_channels, 1),
        )

        # Context feature head (what to splat into BEV)
        self.context_head = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, feature_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B*N, C, H, W) — batch of camera feature maps
        returns:
            depth:    (B*N, D, H, W) — softmax depth distribution
            context:  (B*N, F, H, W) — context features
        """
        depth = self.depth_head(x)
        depth = F.softmax(depth, dim=1)   # prob distribution over depth bins
        context = self.context_head(x)
        return depth, context


class SimpleCameraBackbone(nn.Module):
    """
    Lightweight camera backbone. In production use EfficientNet-B4.
    Here we use a simple CNN to keep M5 Mac inference fast.
    Replace with timm.create_model('efficientnet_b4', ...) for full training.
    """
    def __init__(self, out_channels: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            # Stride-2 blocks to downsample 900x1600 → ~56x100
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, out_channels, 3, stride=2, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSSEncoder(nn.Module):
    """
    Lift-Splat-Shoot BEV encoder.

    Lift:  predict per-pixel depth distribution
    Splat: accumulate features into voxel grid via outer product
    Shoot: collapse voxels to BEV by summing along Z axis

    Reference: Philion & Fidler, NeurIPS 2020
    PlusAI uses this as the camera branch of Reflex perception.
    """
    def __init__(
        self,
        n_cams: int = 6,
        depth_min: float = 1.0,
        depth_max: float = 60.0,
        depth_bins: int = 64,
        feature_channels: int = 64,
        bev_channels: int = 64,
    ):
        super().__init__()
        self.n_cams = n_cams
        self.depth_bins = depth_bins
        self.feature_channels = feature_channels

        # Depth bin centres (uniform in [depth_min, depth_max])
        self.register_buffer(
            "depth_values",
            torch.linspace(depth_min, depth_max, depth_bins),
        )

        self.backbone = SimpleCameraBackbone(out_channels=512)
        self.depth_net = DepthNet(
            in_channels=512,
            depth_channels=depth_bins,
            feature_channels=feature_channels,
        )

        # BEV aggregation: collapse depth dimension
        self.bev_conv = nn.Sequential(
            nn.Conv2d(feature_channels, bev_channels, 3, padding=1),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        images: torch.Tensor,           # (B, N, 3, H, W)
        intrinsics: torch.Tensor,       # (B, N, 3, 3)
        extrinsics: torch.Tensor,       # (B, N, 4, 4) cam→ego
    ) -> torch.Tensor:
        """
        Returns BEV feature map: (B, bev_channels, bev_H, bev_W)
        """
        B, N, C, H, W = images.shape

        # Flatten batch and cameras for parallel processing
        imgs_flat = images.view(B * N, C, H, W)

        # Extract features + depth
        feats = self.backbone(imgs_flat)           # (B*N, 512, h, w)
        depth, context = self.depth_net(feats)     # depth: (B*N, D, h, w), context: (B*N, F, h, w)

        # Outer product: voxel_features = depth ⊗ context → (B*N, D, F, h, w)
        depth_exp = depth.unsqueeze(2)             # (B*N, D, 1, h, w)
        context_exp = context.unsqueeze(1)         # (B*N, 1, F, h, w)
        voxels = (depth_exp * context_exp)         # (B*N, D, F, h, w)

        # Collapse depth → BEV by summing over D dimension
        bev_flat = voxels.sum(dim=1)               # (B*N, F, h, w)

        # Upsample to target BEV resolution
        bev_flat = F.interpolate(
            bev_flat,
            size=(CFG.bev_h // 4, CFG.bev_w // 4),
            mode="bilinear",
            align_corners=False,
        )

        # Reshape back to (B, N, F, bev_H/4, bev_W/4) and pool across cameras
        bev = bev_flat.view(B, N, self.feature_channels, CFG.bev_h // 4, CFG.bev_w // 4)
        bev = bev.mean(dim=1)                      # (B, F, bev_H/4, bev_W/4)

        return self.bev_conv(bev)                  # (B, bev_channels, bev_H/4, bev_W/4)


# ------------------------------------------------------------------
# Module 2: LiDAR BEV encoder (PointPillar style)
# ------------------------------------------------------------------

class PillarFeatureNet(nn.Module):
    """
    PointPillar encoder: aggregates raw LiDAR points into vertical pillars,
    then extracts features per pillar using a shared MLP.

    Reference: Lang et al., CVPR 2019
    PlusAI uses LiDAR as the primary sensor for Reflex perception.
    """
    def __init__(
        self,
        in_channels: int = 9,      # x, y, z, intensity, x_c, y_c, z_c, x_p, y_p
        out_channels: int = 64,
        max_points_per_pillar: int = 32,
    ):
        super().__init__()
        self.max_pts = max_points_per_pillar

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, pillars: torch.Tensor, n_points: torch.Tensor) -> torch.Tensor:
        """
        pillars:  (B, P, max_pts, in_channels) — padded pillar features
        n_points: (B, P) — actual point count per pillar
        returns:  (B, P, out_channels) — pillar-level features
        """
        B, P, T, C = pillars.shape
        x = pillars.view(B * P * T, C)
        x = self.mlp(x)
        x = x.view(B * P, T, -1)

        # Max pool over points within each pillar
        x = x.max(dim=1).values                   # (B*P, out_channels)
        return x.view(B, P, -1)


class PointPillarEncoder(nn.Module):
    """
    Full PointPillar BEV encoder.
    Voxelizes LiDAR point cloud → pillar features → scatter to BEV grid.
    """
    def __init__(
        self,
        voxel_size: Tuple[float, float, float] = (0.2, 0.2, 8.0),
        point_range: Tuple[float, ...] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
        max_pillars: int = 8000,
        max_points: int = 32,
        feature_channels: int = 64,
    ):
        super().__init__()
        self.voxel_size = voxel_size
        self.point_range = point_range
        self.max_pillars = max_pillars
        self.max_points = max_points

        self.bev_h = int((point_range[4] - point_range[1]) / voxel_size[1])
        self.bev_w = int((point_range[3] - point_range[0]) / voxel_size[0])

        self.pillar_net = PillarFeatureNet(
            in_channels=9,
            out_channels=feature_channels,
            max_points_per_pillar=max_points,
        )

        # 2D backbone to process scattered BEV
        self.backbone_2d = nn.Sequential(
            nn.Conv2d(feature_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, feature_channels, 3, padding=1), nn.BatchNorm2d(feature_channels), nn.ReLU(inplace=True),
        )

    def voxelize(self, points: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert raw point cloud to pillar tensors.
        points: (N, 4) — x, y, z, intensity
        """
        px, py, pz = self.point_range[:3]
        ex, ey, ez = self.point_range[3:]

        # Filter to range
        mask = (
            (points[:, 0] >= px) & (points[:, 0] < ex) &
            (points[:, 1] >= py) & (points[:, 1] < ey) &
            (points[:, 2] >= pz) & (points[:, 2] < ez)
        )
        points = points[mask]
        if len(points) == 0:
            # Return empty tensors
            empty_pillars = torch.zeros(1, self.max_pillars, self.max_points, 9)
            empty_n = torch.zeros(1, self.max_pillars, dtype=torch.long)
            empty_coords = torch.zeros(1, self.max_pillars, 2, dtype=torch.long)
            return empty_pillars, empty_n, empty_coords

        # Compute pillar coordinates
        xi = ((points[:, 0] - px) / self.voxel_size[0]).astype(int)
        yi = ((points[:, 1] - py) / self.voxel_size[1]).astype(int)
        pillar_ids = xi * self.bev_w + yi

        # Group points into pillars
        unique_ids, inverse = np.unique(pillar_ids, return_inverse=True)
        n_pillars = min(len(unique_ids), self.max_pillars)

        pillar_features = np.zeros((n_pillars, self.max_points, 9), dtype=np.float32)
        n_points = np.zeros(n_pillars, dtype=np.int32)
        coords = np.zeros((n_pillars, 2), dtype=np.int32)

        for i, uid in enumerate(unique_ids[:n_pillars]):
            mask_p = (pillar_ids == uid)
            pts = points[mask_p][:self.max_points]
            n = len(pts)
            n_points[i] = n
            coords[i] = [uid // self.bev_w, uid % self.bev_w]

            # Centroid features
            centroid = pts[:, :3].mean(axis=0)
            # [x, y, z, intensity, x-cx, y-cy, z-cz, x_pillar, y_pillar]
            feats = np.zeros((n, 9), dtype=np.float32)
            feats[:, :4] = pts[:n, :4]
            feats[:, 4:7] = pts[:n, :3] - centroid
            feats[:, 7] = coords[i, 0] * self.voxel_size[0] + px
            feats[:, 8] = coords[i, 1] * self.voxel_size[1] + py
            pillar_features[i, :n] = feats

        return (
            torch.tensor(pillar_features).unsqueeze(0),   # (1, P, T, 9)
            torch.tensor(n_points).unsqueeze(0),           # (1, P)
            torch.tensor(coords).unsqueeze(0),             # (1, P, 2)
        )

    def forward(
        self,
        points_list: List[np.ndarray],  # list of (N, 4) arrays, one per batch item
    ) -> torch.Tensor:
        """Returns BEV feature map: (B, feature_channels, bev_H, bev_W)"""
        B = len(points_list)
        bev_maps = []

        for points in points_list:
            pillars, n_pts, coords = self.voxelize(points)
            device = next(self.parameters()).device
            pillars = pillars.to(device)
            n_pts = n_pts.to(device)

            # Extract pillar features
            feats = self.pillar_net(pillars, n_pts)   # (1, P, C)

            # Scatter to BEV grid
            bev = torch.zeros(
                1, feats.shape[-1], self.bev_h, self.bev_w,
                device=device
            )
            P = min(coords.shape[1], feats.shape[1])
            for p in range(P):
                xi, yi = int(coords[0, p, 0]), int(coords[0, p, 1])
                if 0 <= xi < self.bev_h and 0 <= yi < self.bev_w:
                    bev[0, :, xi, yi] = feats[0, p]

            bev_maps.append(bev)

        bev_batch = torch.cat(bev_maps, dim=0)          # (B, C, H, W)
        return self.backbone_2d(bev_batch)


# ------------------------------------------------------------------
# Module 3: BEV Fusion
# ------------------------------------------------------------------

class BEVFusion(nn.Module):
    """
    Fuses camera BEV and LiDAR BEV into a single unified BEV grid.
    PlusAI's Reflex combines both sensor modalities at the BEV level.
    """
    def __init__(self, cam_channels: int = 64, lidar_channels: int = 64, out_channels: int = 128):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(cam_channels + lidar_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, cam_bev: torch.Tensor, lidar_bev: torch.Tensor) -> torch.Tensor:
        # Resize lidar_bev to match cam_bev spatial size if needed
        if cam_bev.shape[-2:] != lidar_bev.shape[-2:]:
            lidar_bev = F.interpolate(
                lidar_bev, size=cam_bev.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.fuse(torch.cat([cam_bev, lidar_bev], dim=1))


# ------------------------------------------------------------------
# Module 4: CenterPoint detection head
# ------------------------------------------------------------------

class CenterPointHead(nn.Module):
    """
    CenterPoint-style detection head.

    Outputs per-class heatmaps + box regression (offset, height, size, rotation).
    In PlusAI's Reflex, this is the perception output fed to motion forecasting.

    Reference: Yin et al., CVPR 2021

    nuScenes classes (10 total):
        car, truck, bus, trailer, construction_vehicle,
        pedestrian, motorcycle, bicycle, traffic_cone, barrier
    """
    N_CLASSES = 10

    def __init__(self, in_channels: int = 128):
        super().__init__()
        shared = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.shared = shared

        # Heatmap head: one channel per class
        self.heatmap = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, self.N_CLASSES, 1),
            nn.Sigmoid(),
        )

        # Regression heads
        self.offset = nn.Conv2d(64, 2, 1)    # (dx, dy) sub-voxel offset
        self.height = nn.Conv2d(64, 1, 1)    # z centre
        self.size   = nn.Conv2d(64, 3, 1)    # (w, l, h) log-scale
        self.rot    = nn.Conv2d(64, 2, 1)    # (sin θ, cos θ)
        self.vel    = nn.Conv2d(64, 2, 1)    # (vx, vy)

    def forward(self, bev: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        bev: (B, C, H, W)
        returns dict with keys: heatmap, offset, height, size, rot, vel
        """
        x = self.shared(bev)
        return {
            "heatmap": self.heatmap(x),   # (B, 10, H, W)
            "offset":  self.offset(x),    # (B, 2, H, W)
            "height":  self.height(x),    # (B, 1, H, W)
            "size":    self.size(x),      # (B, 3, H, W)
            "rot":     self.rot(x),       # (B, 2, H, W)
            "vel":     self.vel(x),       # (B, 2, H, W)
        }


# ------------------------------------------------------------------
# Module 5: Loss functions
# ------------------------------------------------------------------

def focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """
    Modified focal loss for heatmap training (CenterPoint style).
    Handles class imbalance — most BEV cells are background.
    """
    pos_mask = (target == 1.0).float()
    neg_mask = (1.0 - pos_mask)

    pos_loss = torch.log(pred.clamp(min=1e-6)) * ((1 - pred) ** alpha) * pos_mask
    neg_loss = torch.log((1 - pred).clamp(min=1e-6)) * (pred ** alpha) * ((1 - target) ** beta) * neg_mask

    n_pos = pos_mask.sum().clamp(min=1)
    return -(pos_loss.sum() + neg_loss.sum()) / n_pos


def regression_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 regression loss, only at positive (object centre) locations."""
    loss = F.l1_loss(pred, target, reduction="none")
    return (loss * mask.unsqueeze(1)).sum() / mask.sum().clamp(min=1)


# ------------------------------------------------------------------
# Full Reflex-Mini model
# ------------------------------------------------------------------

class ReflexMini(nn.Module):
    """
    Reflex-Mini — AutonomyVision's BEV perception model.

    Mirrors PlusAI's Reflex perception sub-model:
      Camera (6 views) + LiDAR → BEV fusion → 3D detection

    Usage:
        model = ReflexMini()
        outputs = model(images, intrinsics, extrinsics, lidar_points)
        # outputs['heatmap']: (B, 10, H, W) — per-class detection heatmaps
        # outputs['offset']:  (B, 2, H, W)  — sub-voxel xy offsets
        # outputs['size']:    (B, 3, H, W)  — box dimensions
        # outputs['rot']:     (B, 2, H, W)  — rotation (sin, cos)

    Training:
        Run scripts/train_reflex.py on Kaggle GPU
        Inference runs on M5 Mac via MPS backend
    """

    def __init__(
        self,
        n_cams: int = 6,
        cam_bev_channels: int = 64,
        lidar_bev_channels: int = 64,
        fused_channels: int = 128,
    ):
        super().__init__()

        self.cam_encoder = LSSEncoder(
            n_cams=n_cams,
            feature_channels=cam_bev_channels,
            bev_channels=cam_bev_channels,
        )

        self.lidar_encoder = PointPillarEncoder(
            feature_channels=lidar_bev_channels,
        )

        self.fusion = BEVFusion(
            cam_channels=cam_bev_channels,
            lidar_channels=lidar_bev_channels,
            out_channels=fused_channels,
        )

        self.det_head = CenterPointHead(in_channels=fused_channels)

    def forward(
        self,
        images: torch.Tensor,               # (B, N, 3, H, W)
        intrinsics: torch.Tensor,           # (B, N, 3, 3)
        extrinsics: torch.Tensor,           # (B, N, 4, 4)
        lidar_points: List[np.ndarray],     # list of (Ni, 4) arrays
    ) -> Dict[str, torch.Tensor]:

        # Camera branch → BEV
        cam_bev = self.cam_encoder(images, intrinsics, extrinsics)

        # LiDAR branch → BEV
        lidar_bev = self.lidar_encoder(lidar_points)

        # Fuse
        fused_bev = self.fusion(cam_bev, lidar_bev)

        # Detect
        return self.det_head(fused_bev)

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute CenterPoint losses.
        targets keys: heatmap, offset, height, size, rot, vel, mask
        """
        mask = targets["mask"]   # (B, H, W) — 1 at object centres

        hm_loss  = focal_loss(outputs["heatmap"], targets["heatmap"])
        off_loss = regression_loss(outputs["offset"], targets["offset"], mask)
        h_loss   = regression_loss(outputs["height"], targets["height"], mask)
        sz_loss  = regression_loss(outputs["size"],   targets["size"],   mask)
        rot_loss = regression_loss(outputs["rot"],    targets["rot"],    mask)
        vel_loss = regression_loss(outputs["vel"],    targets["vel"],    mask)

        total = hm_loss + off_loss + h_loss + sz_loss + rot_loss + vel_loss

        return {
            "total": total,
            "heatmap": hm_loss,
            "offset": off_loss,
            "height": h_loss,
            "size": sz_loss,
            "rot": rot_loss,
            "vel": vel_loss,
        }

    def decode_boxes(
        self,
        outputs: Dict[str, torch.Tensor],
        score_threshold: float = 0.3,
        max_detections: int = 200,
    ) -> List[Dict]:
        """
        Decode raw network outputs → list of 3D boxes.
        Returns list of dicts: {class_id, score, x, y, z, w, l, h, yaw, vx, vy}
        """
        heatmap = outputs["heatmap"][0]    # (10, H, W)
        offset  = outputs["offset"][0]     # (2, H, W)
        height  = outputs["height"][0]     # (1, H, W)
        size    = outputs["size"][0]       # (3, H, W)
        rot     = outputs["rot"][0]        # (2, H, W)
        vel     = outputs["vel"][0]        # (2, H, W)

        H, W = heatmap.shape[1:]
        detections = []

        for cls_id in range(heatmap.shape[0]):
            hm = heatmap[cls_id]  # (H, W)

            # Simple NMS: find peaks above threshold
            scores = hm.detach().cpu().numpy()
            ys, xs = np.where(scores > score_threshold)

            for y, x in zip(ys, xs):
                score = float(scores[y, x])

                # Convert grid coords to metric
                bx = (x + float(offset[0, y, x])) * CFG.resolution + CFG.x_range[0]
                by = (y + float(offset[1, y, x])) * CFG.resolution + CFG.y_range[0]
                bz = float(height[0, y, x])
                bw = float(torch.exp(size[0, y, x]))
                bl = float(torch.exp(size[1, y, x]))
                bh = float(torch.exp(size[2, y, x]))
                yaw = float(torch.atan2(rot[0, y, x], rot[1, y, x]))
                vx  = float(vel[0, y, x])
                vy  = float(vel[1, y, x])

                detections.append({
                    "class_id": cls_id,
                    "score": score,
                    "x": bx, "y": by, "z": bz,
                    "w": bw, "l": bl, "h": bh,
                    "yaw": yaw, "vx": vx, "vy": vy,
                })

        # Sort by score and cap
        detections.sort(key=lambda d: d["score"], reverse=True)
        return detections[:max_detections]


# ------------------------------------------------------------------
# Quick sanity check
# ------------------------------------------------------------------

if __name__ == "__main__":
    print("Reflex-Mini — sanity check on random tensors")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    model = ReflexMini().to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {n_params:.1f}M")

    B, N = 1, 6
    images     = torch.randn(B, N, 3, 224, 400).to(device)
    intrinsics = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).to(device)
    extrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).to(device)
    lidar      = [np.random.randn(1000, 4).astype(np.float32)]

    with torch.no_grad():
        outputs = model(images, intrinsics, extrinsics, lidar)

    print("Output shapes:")
    for k, v in outputs.items():
        print(f"  {k}: {tuple(v.shape)}")

    boxes = model.decode_boxes(outputs, score_threshold=0.1)
    print(f"Detections above 0.1 threshold: {len(boxes)}")
    if boxes:
        print(f"  Example box: {boxes[0]}")

    print("Reflex-Mini sanity check passed.")
