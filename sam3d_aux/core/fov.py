# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Ported from facebookresearch/sam-3d-body @ b5c765a,
# tools/build_fov_estimator.py, under the SAM License. Changes: functions
# instead of the FOVEstimator class; run_fov returns MoGe's *normalized* K
# (the server never denormalizes); fp16 follows the Decision 01 device rule;
# pixel_intrinsics() is the client-side half of the old run_moge.
"""MoGe-2 camera-intrinsics estimator. No web imports."""

from __future__ import annotations

import numpy as np
import torch

MODEL_ID = "Ruicheng/moge-2-vitl-normal"


def uses_fp16(device: str) -> bool:
    """Decision 01: fp16 only on CUDA. On CPU and MPS the output heads crash."""
    return torch.device(device).type == "cuda"


def load_fov(device: str, model_id: str = MODEL_ID) -> torch.nn.Module:
    from moge.model.v2 import MoGeModel

    return MoGeModel.from_pretrained(model_id).to(device).eval()


def run_fov(model: torch.nn.Module, rgb: np.ndarray, device: str) -> np.ndarray:
    """MoGe's normalized 3x3 K: fx and cx in units of W, fy and cy in units of H.

    `rgb` is HxWx3 uint8 RGB.
    """
    image = torch.tensor(rgb / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
    out = model.infer(
        image, use_fp16=uses_fp16(device)
    )  # infer is already inference_mode
    return out["intrinsics"].cpu().numpy()


def pixel_intrinsics(norm_k: np.ndarray, height: int, width: int) -> np.ndarray:
    """sam-3d-body's denormalize_f followed by fx := fy ("override hfov with v_focal").

    Used by the client (Phase 03), the spike and the tests. /analyze never calls it.
    """
    k = np.array(
        [
            [norm_k[0, 0] * width, 0.0, norm_k[0, 2] * width],
            [0.0, norm_k[1, 1] * height, norm_k[1, 2] * height],
            [0.0, 0.0, 1.0],
        ]
    )
    k[0, 0] = k[1, 1]
    return k
