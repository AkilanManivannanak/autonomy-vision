"""
Fallback state machine — mirrors PlusAI's Fallback layer.

PlusAI's AV2.0 stack includes a Fallback system that handles serious hardware
failures and degraded conditions without depending on constant remote supervision.
This module implements that as an explicit safety state machine:

    NORMAL → CAUTION → MINIMAL_RISK → STOP

Transitions are driven by sensor health, fused trust, ODD status, and guardrail
decisions. The state machine is deterministic and auditable — every transition
records the triggering condition, which is exactly what a safety case requires.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class FallbackState(str, Enum):
    NORMAL = "NORMAL"
    CAUTION = "CAUTION"
    MINIMAL_RISK = "MINIMAL_RISK"
    STOP = "STOP"


# Behaviour policy attached to each state
STATE_POLICY = {
    FallbackState.NORMAL: {
        "max_speed_factor": 1.0,
        "following_distance_m": 40,
        "lane_change_allowed": True,
        "description": "Nominal operation, full ODD",
    },
    FallbackState.CAUTION: {
        "max_speed_factor": 0.75,
        "following_distance_m": 60,
        "lane_change_allowed": False,
        "description": "Reduced speed, increased gap, no lane changes",
    },
    FallbackState.MINIMAL_RISK: {
        "max_speed_factor": 0.4,
        "following_distance_m": 90,
        "lane_change_allowed": False,
        "description": "Minimal-risk manoeuvre: slow, hold lane, prepare to stop",
    },
    FallbackState.STOP: {
        "max_speed_factor": 0.0,
        "following_distance_m": 0,
        "lane_change_allowed": False,
        "description": "Controlled stop in lane, hazard lights",
    },
}


@dataclass
class FallbackDecision:
    state: FallbackState
    previous_state: FallbackState
    triggered: bool
    trigger_reason: str
    policy: Dict
    health_summary: Dict
    transition_log: List[str] = field(default_factory=list)


class FallbackMonitor:
    """
    Deterministic fallback state machine.

    Evaluate sensor + guardrail health each frame and escalate / de-escalate
    the fallback state. Escalation is immediate; de-escalation is gated by a
    cooldown so the system does not oscillate (hysteresis).
    """

    def __init__(self, deescalate_cooldown: int = 3):
        self.state = FallbackState.NORMAL
        self.deescalate_cooldown = deescalate_cooldown
        self._frames_since_escalation = 0

    def _required_state(
        self,
        fused_trust: float,
        n_cameras_healthy: int,
        lidar_healthy: bool,
        inside_odd: bool,
        guardrail_decision: str,
    ) -> tuple[FallbackState, str]:
        """Pure function: map health signals to the minimum safe state."""
        # Hard stop conditions
        if not lidar_healthy and n_cameras_healthy <= 2:
            return FallbackState.STOP, "LiDAR down + <=2 cameras healthy: no reliable perception"
        if not inside_odd:
            return FallbackState.MINIMAL_RISK, "Outside operational design domain"
        if guardrail_decision == "fallback":
            return FallbackState.MINIMAL_RISK, "Guardrails escalated to fallback"

        # Graded degradation
        if fused_trust < 0.55:
            return FallbackState.MINIMAL_RISK, f"Fused trust critically low ({fused_trust:.2f})"
        if fused_trust < 0.70 or n_cameras_healthy < 5 or not lidar_healthy:
            reason = []
            if fused_trust < 0.70:
                reason.append(f"fused trust {fused_trust:.2f}")
            if n_cameras_healthy < 5:
                reason.append(f"{n_cameras_healthy}/6 cameras healthy")
            if not lidar_healthy:
                reason.append("LiDAR degraded")
            return FallbackState.CAUTION, "Degraded: " + ", ".join(reason)

        return FallbackState.NORMAL, "All systems nominal"

    def step(
        self,
        fused_trust: float,
        n_cameras_healthy: int,
        lidar_healthy: bool,
        inside_odd: bool = True,
        guardrail_decision: str = "approve",
    ) -> FallbackDecision:
        required, reason = self._required_state(
            fused_trust, n_cameras_healthy, lidar_healthy, inside_odd, guardrail_decision
        )

        order = [FallbackState.NORMAL, FallbackState.CAUTION,
                 FallbackState.MINIMAL_RISK, FallbackState.STOP]
        prev = self.state
        log: List[str] = []

        cur_rank = order.index(self.state)
        req_rank = order.index(required)

        if req_rank > cur_rank:
            # Escalate immediately
            self.state = required
            self._frames_since_escalation = 0
            log.append(f"ESCALATE {prev.value} → {self.state.value}: {reason}")
        elif req_rank < cur_rank:
            # De-escalate only after cooldown (hysteresis)
            self._frames_since_escalation += 1
            if self._frames_since_escalation >= self.deescalate_cooldown:
                # step down one level at a time
                self.state = order[cur_rank - 1]
                self._frames_since_escalation = 0
                log.append(f"DE-ESCALATE {prev.value} → {self.state.value}: conditions improved")
            else:
                log.append(f"HOLD {self.state.value}: cooldown {self._frames_since_escalation}/{self.deescalate_cooldown}")
        else:
            log.append(f"HOLD {self.state.value}: {reason}")

        return FallbackDecision(
            state=self.state,
            previous_state=prev,
            triggered=self.state != FallbackState.NORMAL,
            trigger_reason=reason,
            policy=STATE_POLICY[self.state],
            health_summary={
                "fused_trust": round(fused_trust, 3),
                "cameras_healthy": n_cameras_healthy,
                "lidar_healthy": lidar_healthy,
                "inside_odd": inside_odd,
                "guardrail_decision": guardrail_decision,
            },
            transition_log=log,
        )

    def reset(self):
        self.state = FallbackState.NORMAL
        self._frames_since_escalation = 0


if __name__ == "__main__":
    mon = FallbackMonitor()
    print("Scenario: progressive sensor failure\n")
    scenarios = [
        (0.92, 6, True, True, "approve"),
        (0.68, 5, True, True, "approve"),
        (0.50, 4, True, True, "perturb"),
        (0.40, 2, False, True, "fallback"),
        (0.85, 6, True, True, "approve"),
        (0.90, 6, True, True, "approve"),
        (0.92, 6, True, True, "approve"),
        (0.93, 6, True, True, "approve"),
    ]
    for i, s in enumerate(scenarios):
        d = mon.step(*s)
        print(f"frame {i}: {d.state.value:13s} | {d.transition_log[0]}")
