"""FastAPI backend for the AgriSwarms React UI.

Run from the project folder (the one that contains models/ and backend/):
    uvicorn backend.main:app --reload --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import analyse_image_bytes, load_model

MAX_BYTES = 15 * 1024 * 1024  # 15 MB upload limit
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()  # load once at start-up so the first request is fast
    yield


app = FastAPI(title="AgriSwarms API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "rgb_lr3e4_epoch25 (U-Net, ResNet-18, RGB)"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Upload a JPG, PNG, WEBP or TIFF image.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 15 MB.")
    try:
        return analyse_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
