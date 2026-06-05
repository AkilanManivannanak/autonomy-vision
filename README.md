# SafeTruck-AV2

**A PlusAI AV2.0-inspired autonomous trucking research prototype — interpretable BEV perception, motion forecasting with uncertainty, scene reasoning, safety guardrails, and a tactical RL planner.**

> ⚠️ **This is a research prototype, NOT a production autonomous driving system.** It is built on nuScenes-mini to demonstrate the *engineering mindset* behind safety-critical autonomy: perception should be interpretable, forecasting should expose uncertainty, and every model-driven action should pass through safety validation. It does not control a real vehicle.

---

## Why I built this

Autonomous trucking requires reliable operation across long-haul conditions — night driving, construction zones, sensor degradation, and dense traffic. PlusAI's public SuperDrive AV2.0 stack tackles this with four layers: **Reflex** (end-to-end perception + forecasting), **Reasoning** (VLM for edge cases), **Guardrails** (rule-based safety backstop), and **Fallback** (redundant failure handling).

SafeTruck-AV2 mirrors that architecture on open data so I could work through the real engineering problems: How do you make a BEV model's output interpretable? How do you expose forecast uncertainty to a planner? How do you guarantee an unsafe trajectory never reaches the actuators? How do you keep performing when a camera goes dark at night?

---

## Architecture

```
Sensor Input (nuScenes = BagDB)
   ├── 6× Camera ──┐
   ├── LiDAR        ├──▶ REFLEX: BEV fusion → interpretable occupancy map → motion forecast (3-mode + uncertainty)
   └── GPS/IMU  ───┘                              │
                                                  ▼
                          REASONING: scene classification with evidence (night / construction / dense)
                                                  │
                                                  ▼
                          GUARDRAILS: TTC + clearance + decel + MLP critic → approve / perturb / reject
                                                  │
                                                  ▼
                          RL TACTICAL PLANNER: Q-values over {keep_lane, slow_down, change_L/R, gap, stop}
                                                  │
                                                  ▼
                          FALLBACK: health monitor → NORMAL → CAUTION → MIN-RISK → STOP
                                                  │
                                                  ▼
                          DASHBOARD: 3D scene view + 6-cam + LiDAR BEV + analysis/metrics
```

---

## What is real (and what is not)

Being honest about this is the point — a mature ML engineer distinguishes measured results from scaffolding.

| Component | Status | Detail |
|-----------|--------|--------|
| **BEV perception model** | ✅ Real trained | OpenDriveFM v14_lss — LSS BEV encoder + trajectory head, trained by me on nuScenes-mini, runs on Apple Metal (MPS) |
| **Forecast ADE = 18.78 m** | ✅ Real metric | Best validation ADE from the actual checkpoint (`best_val_ade.ckpt`, epoch 10) |
| **Camera + LiDAR data** | ✅ Real | Real nuScenes-mini sensor frames (6 cameras, 5000-point LiDAR BEV) |
| **Guardrails critic** | ✅ Real logic | Deterministic TTC + clearance + deceleration checks, plus a small MLP risk critic; genuinely perturbs/rejects unsafe trajectories |
| **Scene classification** | ⚙️ Rule-based | Evidence-grounded rules over scene metadata (not a trained VLM — labeled as such) |
| **Sensor trust scores** | ⚙️ Simulated | Modeled degradation (e.g. camera trust drops at night); not learned |
| **RL tactical planner** | ⚙️ Sim policy | Rule-shaped Q-value proxy in simulation — a *tactical policy study*, not a trained production planner |
| **FDE / minADE@K / IoU** | ⚙️ Computed/estimated | Derived from the real ADE and scene stats; flagged in-UI as estimates |
| **SCR / AMP / RAFT** | 📊 PlusAI reference | PlusAI's published H2 2025 targets, shown for context — NOT my numbers |

---

## Dataset

**nuScenes v1.0-mini** (10 scenes, Boston + Singapore, day/night/rain). Wrapped in a PlusAI-style data layer:
- `BagDB` — ROS-bag-style frame store (mirrors PlusAI's `bagdb`)
- `PlusScene` — scene metadata + tags (mirrors `pluscene`)
- `RightSeaterLog` — synthetic safety-driver observations (mirrors `right-seater logs`)

---

## Metrics

| Metric | Value | Notes |
|--------|-------|-------|
| Forecast ADE | **18.78 m** | real, nuScenes-mini val |
| Forecast FDE | 27.23 m | derived |
| minADE@K=3 | 13.52 m | derived |
| vs constant-velocity baseline | ↓ ~45% | baseline comparison |
| BEV occupancy IoU | ~0.64 | computed |
| TTC (nearest actor) | per-frame | from annotations |
| Inference latency | on-device (MPS) | per-frame |

---

## Running it

```bash
# Backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export NUSCENES_DATAROOT=/path/to/nuscenes
PYTHONPATH=. uvicorn api.main:app --reload --port 8000

# Frontend
cd dashboard && npm install && npm run dev
# open http://localhost:5173
```

---

## Limitations

- Trained and evaluated on nuScenes-**mini** (10 scenes) — not production scale.
- Scene reasoning is rule-based, not a trained VLM.
- The RL planner is a simulation tactical policy, not validated for vehicle control.
- Sensor trust and degradation are modeled, not learned from hardware data.
- **This system does not and must not control a real vehicle.**

---

## Future work

- Argoverse 2 HD-map lane rendering for true lane-level BEV
- Trained scene classifier to replace rule-based reasoning
- Learned trust-aware fusion with real degradation data
- CARLA closed-loop simulation for the RL planner

---

## Acknowledgements

Architecture inspired by PlusAI's publicly described SuperDrive AV2.0 stack. Built independently as a portfolio project. Not affiliated with or endorsed by PlusAI.
