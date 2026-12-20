"""Localhost FastAPI + WebSocket server for the GhostRadar V2 dashboard."""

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
    duration_s: float = Field(default=config.DEFAULT_CALIBRATION_DURATION_S, ge=5.0, le=120.0)
    countdown_s: float = Field(default=config.DEFAULT_CALIBRATION_COUNTDOWN_S, ge=0.0, le=30.0)


class SensitivityRequest(BaseModel):
    sensitivity: float = Field(default=1.0, ge=0.5, le=2.5)


class RecordingRequest(BaseModel):
    label: str = Field(default="controlled_walking", min_length=1, max_length=40)
    countdown_s: float = Field(default=config.DEFAULT_RECORDING_COUNTDOWN_S, ge=0.0, le=30.0)
    duration_s: float = Field(default=config.DEFAULT_RECORDING_MAX_DURATION_S, ge=5.0, le=config.DEFAULT_RECORDING_MAX_DURATION_S)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    csi_service.start()
    try:
        yield
    finally:
        csi_service.stop()


app = FastAPI(title="GhostRadar V2 Local Server", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.DASHBOARD_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(config.DASHBOARD_DIR / "index.html")


@app.get("/api/status")
async def get_status():
    return await asyncio.to_thread(csi_service.get_snapshot)


@app.post("/api/calibration/start")
async def start_calibration(body: CalibrationRequest):
    try:
        return await asyncio.to_thread(csi_service.start_calibration, body.duration_s, body.countdown_s)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/calibration/reset")
async def reset_calibration():
    return await asyncio.to_thread(csi_service.reset_calibration)


@app.post("/api/motion/sensitivity")
async def set_sensitivity(body: SensitivityRequest):
    val = await asyncio.to_thread(csi_service.set_sensitivity, body.sensitivity)
    return {"sensitivity": val}


@app.get("/api/recordings")
async def list_recordings():
    return await asyncio.to_thread(csi_service.list_recordings)


@app.post("/api/recordings/start")
async def start_recording(body: RecordingRequest):
    try:
        return await asyncio.to_thread(
            csi_service.start_recording,
            body.label,
            body.countdown_s,
            body.duration_s,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/recordings/stop")
async def stop_recording():
    return await asyncio.to_thread(csi_service.stop_recording)


@app.delete("/api/recordings/{filename}")
async def delete_recording(filename: str):
    deleted = await asyncio.to_thread(csi_service.delete_recording, filename)
    if not deleted:
        raise HTTPException(status_code=404, detail="Recording not found")
    return {"deleted": filename}


@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    interval = 1.0 / config.WS_BROADCAST_HZ
    last_session_id = None
    last_ts_seq = None
    try:
        while True:
            since = last_ts_seq if last_session_id is not None else None
            snapshot = await asyncio.to_thread(csi_service.get_snapshot, since)
            cur_session = snapshot.get("session_id")
            if last_session_id is not None and cur_session != last_session_id:
                snapshot = await asyncio.to_thread(csi_service.get_snapshot, None)
            last_session_id = cur_session
            last_ts_seq = snapshot.get("ts_seq")
            await websocket.send_json(snapshot)
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        pass
