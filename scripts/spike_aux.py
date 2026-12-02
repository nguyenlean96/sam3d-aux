"""Phase 01 spike: time SAM 3D Body's two auxiliary models on one device.

Loads the ViTDet human detector and the MoGe-2 FOV estimator through the
sam-3d-body clone's own adapters (tools/build_detector.py,
tools/build_fov_estimator.py), runs each N times on one image, and compares
the output with the CachyOS reference from plan 01.

    uv run python scripts/spike_aux.py <image> <cpu|mps> [--runs 2] [--fp16 auto|on|off] [--only detector|fov]

MPS fallback must be set in the shell, not here (it is read at torch import):

    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python scripts/spike_aux.py ... mps
"""

from __future__ import annotations

import argparse
import functools
import os
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# The clone is only read: its tools/ adapters need no install (plan 01, card 5).
SAM3D_BODY_DIR = Path(
    os.environ.get("SAM3D_BODY_DIR", "~/projects/community/sam-3d-body")
).expanduser()
sys.path.insert(0, str(SAM3D_BODY_DIR))

from tools.build_detector import HumanDetector
from tools.build_fov_estimator import FOVEstimator

# CachyOS reference for notebook/images/dancing.jpg (plan 01 baseline table).
REF_BOX = np.array([729.32, 109.74, 1529.09, 1453.11])
REF_FY, REF_CX, REF_CY = 2748.13, 1125.0, 750.0
BOX_TOL_PX = 2.0  # card 6
F_TOL_REL, C_TOL_PX = 0.01, 1.0  # card 7


def sync(device: str) -> None:
    """Wait for queued GPU work so wall-clock timings are honest."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device: str):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def peak_rss_gb() -> float:
    # ru_maxrss is bytes on macOS (kilobytes on Linux).
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9


def mem_report(device: str) -> str:
    parts = [f"peak RSS {peak_rss_gb():.2f} GB"]
    if device == "mps":
        parts.append(f"MPS driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
    return ", ".join(parts)


def resolve_fp16(flag: str, device: str) -> bool:
    # "auto" = the CachyOS patch: fp16 only where it is known to work (CUDA).
    # Card 7 tries "on" and "off" explicitly on MPS.
    return {"on": True, "off": False}.get(flag, device == "cuda")


def check_box(boxes: np.ndarray) -> str:
    if len(boxes) != 1:
        return f"FAIL: expected 1 box, got {len(boxes)}"
    err = np.abs(boxes[0] - REF_BOX).max()
    return f"{'PASS' if err <= BOX_TOL_PX else 'FAIL'}: max |Δ| = {err:.2f} px (tol {BOX_TOL_PX})"


def check_k(K: np.ndarray) -> str:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    f_rel = abs(fy - REF_FY) / REF_FY
    ok = (
        f_rel <= F_TOL_REL
        and abs(cx - REF_CX) <= C_TOL_PX
        and abs(cy - REF_CY) <= C_TOL_PX
        and fx == fy
    )
    return f"{'PASS' if ok else 'FAIL'}: fy Δ {f_rel * 100:.3f} %, cx Δ {cx - REF_CX:+.2f}, cy Δ {cy - REF_CY:+.2f}, fx==fy {fx == fy}"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("image", type=Path)
    ap.add_argument("device", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument(
        "--fp16",
        choices=["auto", "on", "off"],
        default="auto",
        help="MoGe mixed precision",
    )
    ap.add_argument("--only", choices=["detector", "fov"], help="run just one model")
    args = ap.parse_args()

    bgr = cv2.imread(str(args.image))  # same as SAM3DBodyEstimator: cv2 → BGR
    if bgr is None:
        sys.exit(f"cannot read {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # what the estimator hands MoGe
    h, w = bgr.shape[:2]
    print(
        f"torch {torch.__version__} | device {args.device} | "
        f"MPS_FALLBACK={os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0')} | image {w}x{h}"
    )

    # Load everything first so the memory line reflects both models resident.
    detector = fov = None
    if args.only in (None, "detector"):
        detector, t = timed(
            lambda: HumanDetector(name="vitdet", device=args.device), args.device
        )
        print(f"[detector] load {t:.1f} s")
    if args.only in (None, "fov"):
        fov, t = timed(
            lambda: FOVEstimator(name="moge2", device=args.device), args.device
        )
        fp16 = resolve_fp16(args.fp16, args.device)
        # run_moge() calls model.infer(img) with infer's default use_fp16=True,
        # which crashes on CPU. Shadow the bound method instead of editing the clone.
        model = fov.fov_estimator
        model.infer = functools.partial(model.infer, use_fp16=fp16)
        print(f"[fov] load {t:.1f} s | use_fp16={fp16}")
    print(f"[mem] after load: {mem_report(args.device)}")

    if detector is not None:
        for i in range(args.runs):
            # Same call as SAM3DBodyEstimator.process_one_image with demo.py's defaults.
            boxes, t = timed(
                lambda: detector.run_human_detection(
                    bgr,
                    det_cat_id=0,
                    bbox_thr=0.8,
                    nms_thr=0.3,
                    default_to_full_image=False,
                ),
                args.device,
            )
            print(f"[detector] run {i + 1}: {t:.2f} s")
        print(
            f"[detector] boxes:\n{np.array2string(boxes, precision=2, suppress_small=True)}"
        )
        print(f"[detector] {check_box(boxes)}")

    if fov is not None:
        for i in range(args.runs):
            cam_int, t = timed(lambda: fov.get_cam_intrinsics(rgb), args.device)
            print(f"[fov] run {i + 1}: {t:.2f} s")
        K = cam_int[0].cpu().numpy()
        print(f"[fov] K:\n{np.array2string(K, precision=2, suppress_small=True)}")
        print(f"[fov] {check_k(K)}")

    print(f"[mem] after runs: {mem_report(args.device)}")


if __name__ == "__main__":
    main()
