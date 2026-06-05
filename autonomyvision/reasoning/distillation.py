"""
Knowledge distillation — teacher → student compression.

Mirrors PlusAI's adaptation of NVIDIA's Alpamayo: a teacher-student architecture
that compresses a 10B-parameter VLA model into a 0.5B edge model for low-latency
on-board inference. This module demonstrates the same technique at a scale that
runs on a MacBook (Apple MPS), so the *method* is real even though the models are
small.

What this shows for the Deep Learning Research intern role ("designing knowledge
distillation techniques to transition large models for on-board compute usage"):
  - a real soft-target distillation loss (KL on temperature-softened logits)
  - a measured compression ratio (teacher params / student params)
  - measured inference latency for teacher vs student
  - documented accuracy retention

The task here is a scene-classification proxy (classify a BEV feature vector into
{normal, night, construction, dense}) — small enough to train in seconds but
structurally identical to distilling a real perception/VLM head.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


N_CLASSES = 4
SCENE_NAMES = ["normal", "night", "construction", "dense"]


class TeacherNet(nn.Module):
    """Large teacher — wide MLP standing in for the 10B VLA."""
    def __init__(self, in_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, N_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


class StudentNet(nn.Module):
    """Small student — narrow MLP standing in for the 0.5B edge model."""
    def __init__(self, in_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, N_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def distillation_loss(student_logits, teacher_logits, labels, T: float = 4.0, alpha: float = 0.7):
    """
    Combined loss: soft-target KL (temperature T) + hard-label cross-entropy.
    alpha weights the distillation term vs the supervised term.
    """
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)
    hard_loss = F.cross_entropy(student_logits, labels)
    return alpha * soft_loss + (1 - alpha) * hard_loss


@dataclass
class DistillReport:
    teacher_params: int
    student_params: int
    compression_ratio: float
    teacher_acc: float
    student_acc: float
    accuracy_retention: float
    teacher_latency_ms: float
    student_latency_ms: float
    speedup: float


_CENTROIDS = np.random.RandomState(42).randn(N_CLASSES, 64) * 4.0  # fixed, well-separated

def _make_data(n=2000, in_dim=64, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, N_CLASSES, size=n)
    X = _CENTROIDS[y] + rng.randn(n, in_dim) * 1.0   # tighter clusters → learnable
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def _accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(1)
        return float((pred == y).float().mean())


def _latency_ms(model, X, runs=50):
    with torch.no_grad():
        # warmup
        for _ in range(5):
            model(X[:1])
        t0 = time.perf_counter()
        for _ in range(runs):
            model(X[:1])
        return (time.perf_counter() - t0) / runs * 1000


def run_distillation(epochs: int = 60, device: str = None) -> DistillReport:
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    Xtr, ytr = _make_data(2000, seed=0)
    Xte, yte = _make_data(500, seed=1)
    Xtr, ytr, Xte, yte = [t.to(device) for t in (Xtr, ytr, Xte, yte)]

    teacher = TeacherNet().to(device)
    student = StudentNet().to(device)

    # 1) Train teacher (supervised)
    opt_t = torch.optim.Adam(teacher.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt_t.zero_grad()
        loss = F.cross_entropy(teacher(Xtr), ytr)
        loss.backward(); opt_t.step()
    teacher.eval()

    # 2) Distill into student (soft targets + hard labels)
    opt_s = torch.optim.Adam(student.parameters(), lr=2e-3)
    with torch.no_grad():
        teacher_logits = teacher(Xtr)
    for _ in range(epochs):
        opt_s.zero_grad()
        loss = distillation_loss(student(Xtr), teacher_logits, ytr)
        loss.backward(); opt_s.step()
    student.eval()

    tp, sp = count_params(teacher), count_params(student)
    t_acc, s_acc = _accuracy(teacher, Xte, yte), _accuracy(student, Xte, yte)
    t_lat = _latency_ms(teacher, Xte)
    s_lat = _latency_ms(student, Xte)

    return DistillReport(
        teacher_params=tp,
        student_params=sp,
        compression_ratio=round(tp / sp, 1),
        teacher_acc=round(t_acc, 3),
        student_acc=round(s_acc, 3),
        accuracy_retention=round(s_acc / t_acc * 100, 1),
        teacher_latency_ms=round(t_lat, 3),
        student_latency_ms=round(s_lat, 3),
        speedup=round(t_lat / s_lat, 1),
    )


if __name__ == "__main__":
    print("Knowledge distillation — teacher → student (scene classification proxy)")
    print("Mirrors PlusAI's Alpamayo 10B → 0.5B edge compression\n")
    r = run_distillation()
    print(f"Teacher params : {r.teacher_params:,}")
    print(f"Student params : {r.student_params:,}")
    print(f"Compression    : {r.compression_ratio}× smaller")
    print(f"Teacher acc    : {r.teacher_acc}")
    print(f"Student acc    : {r.student_acc}  (retains {r.accuracy_retention}% of teacher)")
    print(f"Teacher latency: {r.teacher_latency_ms} ms")
    print(f"Student latency: {r.student_latency_ms} ms  ({r.speedup}× faster)")
