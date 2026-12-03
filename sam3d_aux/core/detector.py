# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Ported from facebookresearch/sam-3d-body @ b5c765a, tools/build_detector.py,
# under the SAM License. Changes: ViTDet only (sam3 branch dropped), functions
# instead of the HumanDetector class, device passed in, and the unused
# nms_thr / default_to_full_image arguments removed (demo.py passes
# default_to_full_image=False, which is what this always does).
"""ViTDet (Cascade Mask R-CNN, ViT-H) person detector. No web imports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
    "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
)
CONFIG_PATH = Path(__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
IMAGE_SIZE = 1024
PERSON = 0  # COCO class id


def load_detector(device: str, checkpoint: str | None = None) -> torch.nn.Module:
    """Build ViTDet from the LazyConfig and load weights (2.77 GB, cached after first run)."""
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import LazyConfig, instantiate

    cfg = LazyConfig.load(str(CONFIG_PATH))
    cfg.train.init_checkpoint = checkpoint or CHECKPOINT_URL
    for i in range(3):  # the 3 cascade stages
        cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    model = instantiate(cfg.model)
    DetectionCheckpointer(model).load(cfg.train.init_checkpoint)
    return model.to(device).eval()


def run_detector(
    model: torch.nn.Module, bgr: np.ndarray, bbox_thr: float = 0.8
) -> np.ndarray:
    """Person boxes in original-image pixels: (N, 4) x1 y1 x2 y2. N may be 0.

    `bgr` is HxWx3 uint8 BGR, as cv2.imread / cv2.imdecode return it.
    """
    import detectron2.data.transforms as T

    height, width = bgr.shape[:2]
    resize = T.ResizeShortestEdge(short_edge_length=IMAGE_SIZE, max_size=IMAGE_SIZE)
    resized = resize(T.AugInput(bgr)).apply_image(bgr)
    image = torch.as_tensor(resized.astype("float32").transpose(2, 0, 1))

    # GeneralizedRCNN moves the input to its own device and rescales the boxes
    # back to (height, width), so the output is in original pixels.
    with torch.no_grad():
        out = model([{"image": image, "height": height, "width": width}])
    instances = out[0]["instances"]

    keep = (instances.pred_classes == PERSON) & (instances.scores > bbox_thr)
    boxes = instances.pred_boxes.tensor[keep].cpu().numpy()
    order = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0]))
    return boxes[order]
