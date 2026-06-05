"""Smoke tests for BagDB, PlusScene, RightSeaterLog — no nuScenes data needed."""
import pytest
from autonomyvision.data.pluscene import PlusScene, SceneEntry
from autonomyvision.data.right_seater import RightSeaterLog, RightSeaterEntry
from autonomyvision.guardrails.critic import GuardrailsCritic, Decision
from autonomyvision.evaluation.metrics import EvalReport, SceneResult, PLUSAI_TARGETS
import numpy as np
import tempfile, os


def test_plusai_targets_known():
    assert PLUSAI_TARGETS["scr"] == 0.901
    assert PLUSAI_TARGETS["amp"] == 0.992
    assert PLUSAI_TARGETS["raft"] == 0.790


def test_guardrails_approves_safe_trajectory():
    critic = GuardrailsCritic()
    traj = np.column_stack([np.linspace(0, 20, 12), np.zeros(12)])
    objects = [{"position": [50.0, 5.0], "velocity": [0.0, 0.0], "size": [2.0, 4.5]}]
    decision = critic.evaluate(traj, objects, ego_speed=10.0)
    assert decision.is_safe


def test_guardrails_rejects_collision_trajectory():
    critic = GuardrailsCritic(min_ttc=2.5)
    traj = np.column_stack([np.linspace(0, 20, 12), np.zeros(12)])
    # Object directly in path, very close
    objects = [{"position": [3.0, 0.0], "velocity": [0.0, 0.0], "size": [2.0, 4.5]}]
    decision = critic.evaluate(traj, objects, ego_speed=15.0)
    assert not decision.is_safe or decision.decision.value in ("perturb", "reject", "fallback")


def test_eval_report_kpis():
    results = [
        SceneResult("b1", "scene_1", 40, 40, True, 0),
        SceneResult("b2", "scene_2", 40, 39, True, 0),
        SceneResult("b3", "scene_3", 40, 38, False, 1),
    ]
    report = EvalReport(results)
    assert 0 <= report.scr <= 1
    assert 0 <= report.amp <= 1
    assert 0 <= report.raft <= 1
    cmp = report.vs_plusai_targets()
    assert "scr" in cmp and "amp" in cmp and "raft" in cmp


def test_scene_entry_rag_document():
    entry = SceneEntry(
        bag_id="abc123",
        scene_name="scene-0001",
        location="boston-seaport",
        scene_type="construction_zone",
        n_frames=40,
        duration_seconds=20.0,
        total_objects=120,
        avg_objects_per_frame=3.0,
        vehicle_count=80,
        pedestrian_count=40,
    )
    doc = entry.to_rag_document()
    assert "construction_zone" in doc
    assert "boston-seaport" in doc
    assert "scene-0001" in doc


def test_right_seater_entry_rag_document():
    entry = RightSeaterEntry(
        entry_id="RSL-abc12345",
        bag_id="abc12345",
        scene_name="scene-0001",
        scene_type="night_driving",
        timestamp_utc="2025-06-01T08:00:00Z",
        driver_id="RS-07",
        location="boston-seaport",
        observation="Night segment: system maintained lane tracking. No intervention.",
        intervention=False,
    )
    doc = entry.to_rag_document()
    assert "RS-07" in doc
    assert "night_driving" in doc
    assert "No intervention" in doc
