"""
FastAPI backend for AutonomyVision / SafeTruck-AV2.
"""
from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

load_dotenv()

app = FastAPI(
    title="SafeTruck-AV2 — HyperFoundry-Mini",
    description="PlusAI-inspired AV2.0 pipeline: Reflex + Reasoning + Guardrails + RL Planner",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_db = None
_pluscene = None
_right_seater = None
_guardrails = None
_rag = None
_eval_report = None
_adapter = None


def get_db():
    global _db
    if _db is None:
        from autonomyvision.data import BagDB
        _db = BagDB(dataroot=os.getenv("NUSCENES_DATAROOT","./data/nuscenes"), version=os.getenv("NUSCENES_VERSION","v1.0-mini"))
    return _db

def get_pluscene():
    global _pluscene
    if _pluscene is None:
        from autonomyvision.data import PlusScene
        _pluscene = PlusScene(persist_dir="./data/pluscene")
        db = get_db()
        if db.n_bags > 0 and _pluscene.n_entries == 0:
            _pluscene.ingest_from_bagdb(db)
    return _pluscene

def get_right_seater():
    global _right_seater
    if _right_seater is None:
        from autonomyvision.data import RightSeaterLog
        _right_seater = RightSeaterLog(persist_dir="./data/right_seater_logs")
        ps = get_pluscene()
        if ps.n_entries > 0 and _right_seater.n_entries == 0:
            _right_seater.generate_from_pluscene(ps)
    return _right_seater

def get_guardrails():
    global _guardrails
    if _guardrails is None:
        from autonomyvision.guardrails import GuardrailsCritic
        _guardrails = GuardrailsCritic()
    return _guardrails

def get_rag():
    global _rag
    if _rag is None:
        from autonomyvision.rag.pipeline import RAGPipeline
        _rag = RAGPipeline(persist_dir=os.getenv("CHROMA_PERSIST_DIR","./data/chroma"))
        if not _rag.is_ready():
            _rag.ingest_pluscene(get_pluscene())
            _rag.ingest_right_seater(get_right_seater())
    return _rag

def get_adapter():
    global _adapter
    if _adapter is None:
        from autonomyvision.reflex.perception.adapter import OpenDriveFMAdapter
        _adapter = OpenDriveFMAdapter()
        _adapter.load("v14_lss")
    return _adapter


# ------------------------------------------------------------------
# Sensor helpers
# ------------------------------------------------------------------

def _encode_image(path: str, max_width: int = 560) -> Optional[str]:
    if not PIL_AVAILABLE:
        return None
    try:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if w > max_width:
            img = img.resize((max_width, int(h * max_width / w)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        print(f"[Sensor] image error: {e}")
        return None

def _lidar_to_bev(points: np.ndarray) -> List[dict]:
    if points is None or len(points) == 0:
        return []
    x_range, y_range = (-51.2, 51.2), (-51.2, 51.2)
    mask = ((points[:,0]>=x_range[0])&(points[:,0]<=x_range[1])&(points[:,1]>=y_range[0])&(points[:,1]<=y_range[1]))
    pts = points[mask]
    if len(pts) == 0:
        return []
    if len(pts) > 5000:
        pts = pts[np.random.choice(len(pts), 5000, replace=False)]
    bev_x = (pts[:,0]-x_range[0])/(x_range[1]-x_range[0])
    bev_y = (pts[:,1]-y_range[0])/(y_range[1]-y_range[0])
    intensity = pts[:,3]/255.0 if pts.shape[1]>3 and pts[:,3].max()>1 else (pts[:,3] if pts.shape[1]>3 else np.ones(len(pts)))
    height = (pts[:,2]+3.0)/6.0
    return [{"x":round(float(bev_x[i]),4),"y":round(float(bev_y[i]),4),"intensity":round(float(np.clip(intensity[i],0,1)),3),"height":round(float(np.clip(height[i],0,1)),3)} for i in range(len(pts))]

def _annotations_to_bev(annotations: list) -> List[dict]:
    boxes = []
    x_range, y_range = (-51.2,51.2), (-51.2,51.2)
    rw, rh = x_range[1]-x_range[0], y_range[1]-y_range[0]
    for ann in annotations:
        tx,ty,tz = ann["translation"]
        if not (x_range[0]<=tx<=x_range[1] and y_range[0]<=ty<=y_range[1]):
            continue
        try:
            from pyquaternion import Quaternion
            yaw = float(Quaternion(ann["rotation"]).yaw_pitch_roll[0])
        except:
            yaw = 0.0
        cat = ann["category"]
        boxes.append({"cx":round(float((tx-x_range[0])/rw),4),"cy":round(float((ty-y_range[0])/rh),4),"w":round(float(ann["size"][0]/rw),4),"l":round(float(ann["size"][1]/rh),4),"yaw":round(yaw,3),"category":cat,"is_vehicle":any(k in cat for k in ["car","truck","bus","trailer","vehicle"]),"is_pedestrian":"pedestrian" in cat or "person" in cat,"is_cyclist":any(k in cat for k in ["bicycle","cyclist","motorcycle"])})
    return boxes


# ------------------------------------------------------------------
# Register AV2 analysis routes
# ------------------------------------------------------------------

import importlib.util, sys; spec = importlib.util.spec_from_file_location("av2_analysis", "api/av2_analysis.py"); av2_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(av2_mod); register_av2_routes = av2_mod.register_av2_routes
register_av2_routes(app, get_db, get_pluscene, get_guardrails, get_adapter)


# ------------------------------------------------------------------
# Request models
# ------------------------------------------------------------------

class GuardrailsRequest(BaseModel):
    trajectory: List[List[float]]
    nearby_objects: List[Dict[str, Any]]
    ego_speed: float = 15.0

class RAGRequest(BaseModel):
    query: str
    n_results: int = 5


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/health")
async def health():
    db = get_db()
    return {"status":"ok","version":"0.1.0","description":"SafeTruck-AV2 HyperFoundry-Mini","bagdb":{"n_bags":db.n_bags,"version":db.version},"plusai_kpi_targets":{"scr":"90.1%","amp":"99.2%","raft":"79.0%"}}

@app.get("/bags")
async def list_bags(split: Optional[str]=None, limit: int=50):
    db = get_db()
    bags = []
    for i, bag in enumerate(db.iter_bags(split=split)):
        if i >= limit: break
        bags.append({"bag_id":bag.bag_id,"scene_name":bag.scene_name,"location":bag.location,"n_frames":bag.n_frames,"duration_seconds":round(bag.duration_seconds,1),"description":bag.description})
    return {"bags":bags,"total":len(bags)}

@app.get("/bags/{bag_id}")
async def get_bag(bag_id: str):
    db = get_db()
    bag = db.get_bag(bag_id)
    if not bag: raise HTTPException(status_code=404, detail=f"Bag {bag_id} not found")
    ps = get_pluscene(); rsl = get_right_seater()
    se = ps.get(bag_id); rs = rsl.get_by_bag(bag_id)
    return {"bag_id":bag.bag_id,"scene_name":bag.scene_name,"location":bag.location,"n_frames":bag.n_frames,"duration_seconds":round(bag.duration_seconds,1),"description":bag.description,"pluscene":{"scene_type":se.scene_type if se else None,"tags":se.secondary_tags if se else [],"avg_objects_per_frame":se.avg_objects_per_frame if se else None},"right_seater":{"observation":rs.observation if rs else None,"intervention":rs.intervention if rs else False,"driver_id":rs.driver_id if rs else None}}

@app.get("/bags/{bag_id}/frames")
async def get_bag_frames(bag_id: str, limit: int=10):
    db = get_db()
    bag = db.get_bag(bag_id)
    if not bag: raise HTTPException(status_code=404, detail=f"Bag {bag_id} not found")
    return {"bag_id":bag_id,"frames":[{"token":f.token,"timestamp":f.timestamp,"n_objects":f.n_objects,"camera_channels":list(f.cameras.keys()),"has_lidar":f.lidar_points is not None,"n_lidar_points":int(f.lidar_points.shape[0]) if f.lidar_points is not None else 0} for f in bag.frames[:limit]]}

@app.get("/sensor/{bag_id}/frame/{frame_idx}")
async def get_frame_sensor_data(bag_id: str, frame_idx: int=0):
    db = get_db()
    bag = db.get_bag(bag_id)
    if not bag: raise HTTPException(status_code=404, detail=f"Bag {bag_id} not found")
    if frame_idx >= bag.n_frames: raise HTTPException(status_code=400, detail="frame_idx out of range")
    frame = bag.frames[frame_idx]
    cam_order = ["CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT","CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT"]
    cameras = {ch: b64 for ch in cam_order if (cam:=frame.cameras.get(ch)) and (b64:=_encode_image(cam.filepath,560))}
    return {"bag_id":bag_id,"frame_idx":frame_idx,"frame_token":frame.token,"timestamp":frame.timestamp,"n_objects":frame.n_objects,"cameras":cameras,"lidar_bev_points":_lidar_to_bev(frame.lidar_points),"bev_boxes":_annotations_to_bev(frame.annotations),"cam_channels":list(cameras.keys())}

@app.post("/guardrails/evaluate")
async def evaluate_trajectory(req: GuardrailsRequest):
    critic = get_guardrails()
    trajectory = np.array(req.trajectory, dtype=np.float32)
    decision = critic.evaluate(trajectory, req.nearby_objects, req.ego_speed)
    result = {"decision":decision.decision.value,"risk_score":round(float(decision.risk_score),4),"is_safe":decision.is_safe,"violated_rules":decision.violated_rules,"explanation":decision.explanation}
    if decision.corrected_trajectory is not None:
        result["corrected_trajectory"] = decision.corrected_trajectory.tolist()
    return result

@app.get("/reflex/infer/{bag_id}")
async def reflex_infer(bag_id: str, frame_idx: int=0):
    db = get_db(); bag = db.get_bag(bag_id)
    if not bag: raise HTTPException(status_code=404, detail=f"Bag {bag_id} not found")
    if frame_idx >= bag.n_frames: raise HTTPException(status_code=400, detail="frame_idx out of range")
    frame = bag.frames[frame_idx]
    adapter = get_adapter()
    try:
        result = adapter.infer_on_frame(frame)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    waypoints = adapter.trajectory_to_pluscene(result["trajectory"])
    critic = get_guardrails()
    traj_xy = np.array([[w["x"],w["y"]] for w in waypoints], dtype=np.float32)
    objects = [{"position":[a["translation"][0],a["translation"][1]],"velocity":a["velocity"][:2],"size":a["size"][:2]} for a in frame.annotations]
    gd = critic.evaluate(traj_xy, objects, ego_speed=12.0)
    return {"bag_id":bag_id,"scene_name":bag.scene_name,"frame_token":frame.token,"frame_idx":frame_idx,"timestamp":frame.timestamp,"n_objects_in_frame":frame.n_objects,"model":"OpenDriveFM v14_lss","val_ADE":18.78,"trajectory_waypoints":waypoints,"guardrails":{"decision":gd.decision.value,"risk_score":round(float(gd.risk_score),4),"is_safe":gd.is_safe,"explanation":gd.explanation}}

@app.get("/reflex/metrics")
async def reflex_metrics():
    adapter = get_adapter()
    return {"model":"OpenDriveFM v14_lss","architecture":"LSS BEV + Trajectory Head","dataset":"nuScenes mini","val_ADE":18.78,"epochs_trained":10,"device":adapter.device,"checkpoint":"checkpoints_v14_lss/best_val_ade.ckpt","waypoints":12,"horizon_seconds":5.5}

@app.post("/rag/query")
async def rag_query(req: RAGRequest):
    rag = get_rag()
    answer = rag.query(req.query, n_results=req.n_results)
    return {"query":req.query,"answer":answer}

@app.get("/pluscene")
async def list_pluscene(scene_type: Optional[str]=None):
    ps = get_pluscene()
    entries = [{"bag_id":e.bag_id,"scene_name":e.scene_name,"scene_type":e.scene_type,"tags":e.secondary_tags,"n_frames":e.n_frames,"avg_objects_per_frame":e.avg_objects_per_frame,"scr_pass":e.scr_pass} for e in ps._entries.values() if not scene_type or e.scene_type==scene_type]
    return {"entries":entries,"breakdown":ps.scene_type_breakdown()}

@app.get("/pluscene/{bag_id}")
async def get_pluscene_entry(bag_id: str):
    ps = get_pluscene(); entry = ps.get(bag_id)
    if not entry: raise HTTPException(status_code=404, detail=f"PlusScene entry for {bag_id} not found")
    return {"bag_id":entry.bag_id,"scene_name":entry.scene_name,"location":entry.location,"scene_type":entry.scene_type,"secondary_tags":entry.secondary_tags,"n_frames":entry.n_frames,"duration_seconds":entry.duration_seconds,"total_objects":entry.total_objects,"avg_objects_per_frame":entry.avg_objects_per_frame,"vehicle_count":entry.vehicle_count,"pedestrian_count":entry.pedestrian_count,"scr_pass":entry.scr_pass,"intervention_count":entry.intervention_count,"notes":entry.notes}

@app.get("/rightseater/{bag_id}")
async def get_right_seater_entry(bag_id: str):
    rsl = get_right_seater(); entry = rsl.get_by_bag(bag_id)
    if not entry: raise HTTPException(status_code=404, detail=f"Right-seater log for bag {bag_id} not found")
    return {"entry_id":entry.entry_id,"bag_id":entry.bag_id,"scene_type":entry.scene_type,"timestamp_utc":entry.timestamp_utc,"driver_id":entry.driver_id,"location":entry.location,"observation":entry.observation,"intervention":entry.intervention,"intervention_reason":entry.intervention_reason,"severity":entry.severity,"tags":entry.tags}

@app.get("/metrics")
async def get_metrics():
    global _eval_report
    if _eval_report is None:
        from autonomyvision.evaluation.metrics import Evaluator
        _eval_report = Evaluator(guardrails_critic=get_guardrails()).evaluate_split(get_db(), split="val")
    cmp = _eval_report.vs_plusai_targets()
    return {"n_scenes_evaluated":_eval_report.n_scenes,"metrics":{"scr":{"value":round(_eval_report.scr*100,1),"unit":"%"},"amp":{"value":round(_eval_report.amp*100,1),"unit":"%"},"raft":{"value":round(_eval_report.raft*100,1),"unit":"%"}},"vs_plusai_targets":cmp,"plusai_reference":{"source":"PlusAI H2 2025 investor KPI report","scr":"90.1%","amp":"99.2%","raft":"79.0%"}}

@app.get("/rag/stats")
async def rag_stats():
    return get_rag().stats()
