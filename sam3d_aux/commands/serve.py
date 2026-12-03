"""POST /analyze and GET /health: both aux models resident, one inference at a time."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import torch
import typer
from fastapi import FastAPI, Form, HTTPException, UploadFile
from pydantic import BaseModel

from sam3d_aux._warnings import silence_known
from sam3d_aux.core import detector, fov

logger = logging.getLogger(__name__)


class Device(str, Enum):
    mps = "mps"
    cpu = "cpu"
    cuda = "cuda"


@dataclass(frozen=True)
class Settings:
    detector_device: str = "mps"  # Decision 01 (a)
    fov_device: str = "mps"  # Decision 01 (a); precision follows fov.uses_fp16
    warmup: bool = True
    warmup_image: Path | None = None  # a real photo with a person; noise if None


class ModelStatus(BaseModel):
    loaded: bool
    device: str
    precision: str


class HealthResponse(BaseModel):
    status: str
    models: dict[str, ModelStatus]


class AnalyzeResponse(BaseModel):
    boxes: list[list[float]]  # [x1/W, y1/H, x2/W, y2/H]
    intrinsics: list[list[float]]  # MoGe's normalized 3x3 K, untouched
    width: int  # debugging only: the client multiplies by its own W, H
    height: int
    timings_ms: dict[str, float]


def _decode(data: bytes) -> np.ndarray | None:
    """BGR uint8, the same decoder demo.py uses (cv2), or None."""
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def _analyze(app: FastAPI, bgr: np.ndarray, bbox_thr: float) -> AnalyzeResponse:
    """Blocking. Call it under app.state.lock, in a worker thread."""
    s: Settings = app.state.settings
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Both runners end in .cpu(), which waits for the GPU, so wall-clock is honest.
    t0 = time.perf_counter()
    boxes = detector.run_detector(app.state.detector, bgr, bbox_thr=bbox_thr)
    t1 = time.perf_counter()
    norm_k = fov.run_fov(app.state.fov, rgb, s.fov_device)
    t2 = time.perf_counter()

    # Return the MPS allocator's cached activations (~4 GB) to the OS, so macOS
    # doesn't compress them while idle and decompress them on the next request.
    if "mps" in (s.detector_device, s.fov_device):
        torch.mps.empty_cache()

    scale = np.array([w, h, w, h], dtype=np.float64)
    return AnalyzeResponse(
        boxes=(boxes.astype(np.float64) / scale).tolist(),  # (0, 4) → []
        intrinsics=norm_k.tolist(),
        width=w,
        height=h,
        timings_ms={"detect": (t1 - t0) * 1e3, "fov": (t2 - t1) * 1e3},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    s: Settings = app.state.settings
    logger.info("loading ViTDet on %s", s.detector_device)
    app.state.detector = detector.load_detector(s.detector_device)
    logger.info(
        "loading MoGe-2 on %s (fp16=%s)", s.fov_device, fov.uses_fp16(s.fov_device)
    )
    app.state.fov = fov.load_fov(s.fov_device)

    if s.warmup:
        # Decision 01: run 1 on MPS is ~1.4–2 s slower. Pay that here, not on
        # the first real request. Noise at a typical 3:2 size is enough.
        t0 = time.perf_counter()
        bgr = _decode(s.warmup_image.read_bytes()) if s.warmup_image else None
        if bgr is None:
            bgr = np.random.default_rng(0).integers(
                0, 256, (1500, 2250, 3), dtype=np.uint8
            )
        _analyze(app, bgr, bbox_thr=0.8)
        logger.info("warm-up done in %.1f s", time.perf_counter() - t0)

    yield
    app.state.detector = app.state.fov = None


def create_app(settings: Settings = Settings()) -> FastAPI:
    app = FastAPI(title="sam3d-aux", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.detector = app.state.fov = None
    app.state.lock = asyncio.Lock()  # one MPS device, two big models: no concurrency

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        s: Settings = app.state.settings
        return HealthResponse(
            status="ok",
            models={
                "detector": ModelStatus(
                    loaded=app.state.detector is not None,
                    device=s.detector_device,
                    precision="fp32",
                ),
                "fov": ModelStatus(
                    loaded=app.state.fov is not None,
                    device=s.fov_device,
                    precision="fp16" if fov.uses_fp16(s.fov_device) else "fp32",
                ),
            },
        )

    @app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(
        image: UploadFile,
        bbox_thr: Annotated[float, Form(ge=0.0, le=1.0)] = 0.8,  # demo.py --bbox_thresh
    ) -> AnalyzeResponse:
        bgr = _decode(await image.read())
        if bgr is None:
            raise HTTPException(
                status_code=400, detail="could not decode image (send JPEG or PNG)"
            )
        # Waiting requests queue on the event loop, not in the thread pool.
        async with app.state.lock:
            return await asyncio.to_thread(_analyze, app, bgr, bbox_thr)

    return app


def serve(
    host: Annotated[
        str, typer.Option(help="Bind address. 0.0.0.0 exposes it on the LAN.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    detector_device: Annotated[
        Device, typer.Option(help="ViTDet device (Decision 01: mps).")
    ] = Device.mps,
    fov_device: Annotated[
        Device, typer.Option(help="MoGe-2 device (Decision 01: mps; fp32 follows).")
    ] = Device.mps,
    warmup: Annotated[
        bool, typer.Option(help="One inference per model before serving.")
    ] = True,
    warmup_image: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Photo with a person, for warm-up."
        ),
    ] = None,
) -> None:
    """Load both aux models and serve /analyze."""
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    silence_known()
    app = create_app(
        Settings(detector_device.value, fov_device.value, warmup, warmup_image)
    )
    uvicorn.run(app, host=host, port=port)
