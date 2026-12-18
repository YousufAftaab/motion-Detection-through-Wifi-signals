"""Localhost FastAPI + WebSocket server for the GhostRadar dashboard."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import config
from backend.serial_reader import CSISerialService

csi_service = CSISerialService()


class CalibrationRequest(BaseModel):
    duration_s: float = Field(default=config.DEFAULT_CALIBRATION_DURATION_S, ge=5.0, le=60.0)


class SensitivityRequest(BaseModel):
    sensitivity: float = Field(default=1.0, ge=0.5, le=2.5)


class RecordingRequest(BaseModel):
    label: str = Field(default="movement", min_length=1, max_length=40)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    csi_service.start()
    try:
        yield
    finally:
        csi_service.stop()


app = FastAPI(title="GhostRadar Local Server", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.DASHBOARD_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(config.DASHBOARD_DIR / "index.html")


@app.get("/api/status")
async def get_status():
    return csi_service.get_snapshot()


@app.post("/api/calibration/start")
async def start_calibration(body: CalibrationRequest):
    with csi_service._lock:
        csi_service.calibration.start(duration_s=body.duration_s)
        return csi_service.calibration.status()


@app.post("/api/calibration/reset")
async def reset_calibration():
    with csi_service._lock:
        csi_service.calibration.reset()
        return csi_service.calibration.status()


@app.post("/api/motion/sensitivity")
async def set_sensitivity(body: SensitivityRequest):
    with csi_service._lock:
        val = csi_service.detector.set_sensitivity(body.sensitivity)
        return {"sensitivity": val}


@app.get("/api/recordings")
async def list_recordings():
    with csi_service._lock:
        return csi_service.recorder.status()


@app.post("/api/recordings/start")
async def start_recording(body: RecordingRequest):
    with csi_service._lock:
        cal_meta = csi_service.calibration.status()
        return csi_service.recorder.start(label=body.label, calibration_meta=cal_meta)


@app.post("/api/recordings/stop")
async def stop_recording():
    with csi_service._lock:
        return csi_service.recorder.stop()


@app.delete("/api/recordings/{filename}")
async def delete_recording(filename: str):
    with csi_service._lock:
        deleted = csi_service.recorder.delete_file(filename)
    if not deleted:
        raise HTTPException(status_code=404, detail="Recording not found")
    return {"deleted": filename}


@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    interval = 1.0 / config.WS_BROADCAST_HZ
    try:
        while True:
            snapshot = csi_service.get_snapshot()
            await websocket.send_json(snapshot)
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        pass
