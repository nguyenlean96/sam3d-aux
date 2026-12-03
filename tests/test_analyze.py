"""Parity: /analyze against the Phase 01 CachyOS reference for dancing.jpg.

SAM3D_TEST_IMAGE=~/projects/community/sam-3d-body/notebook/images/dancing.jpg uv run pytest
"""

import os
from pathlib import Path

import numpy as np
import pytest

IMAGE = os.environ.get("SAM3D_TEST_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="SAM3D_TEST_IMAGE not set")

W, H = 2250, 1500
REF_BOX = np.array([729.32, 109.74, 1529.09, 1453.11])
REF_FY, REF_CX, REF_CY = 2748.13, 1125.0, 750.0
BOX_TOL_PX, F_TOL_REL, C_TOL_PX = 2.0, 0.01, 1.0  # plan 01 cards 6/7


@pytest.fixture(scope="module")
def client():
    # Imported here so a skipped run never loads detectron2 or MoGe.
    from fastapi.testclient import TestClient

    from sam3d_aux.commands.serve import Settings, create_app

    # `with` runs the lifespan: models load once for the whole module.
    with TestClient(create_app(Settings(warmup=False))) as c:
        yield c


@pytest.fixture(scope="module")
def image_bytes() -> bytes:
    return Path(IMAGE).expanduser().read_bytes()


def post(client, data: bytes, **form):
    return client.post(
        "/analyze", files={"image": ("dancing.jpg", data, "image/jpeg")}, data=form
    )


def test_health_reports_decision_01(client):
    models = client.get("/health").json()["models"]
    assert models["detector"] == {"loaded": True, "device": "mps", "precision": "fp32"}
    assert models["fov"] == {"loaded": True, "device": "mps", "precision": "fp32"}


def test_analyze_matches_reference(client, image_bytes):
    from sam3d_aux.core.fov import pixel_intrinsics

    r = post(client, image_bytes)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (W, H)

    boxes = np.array(body["boxes"]) * [W, H, W, H]
    assert boxes.shape == (1, 4)
    assert np.abs(boxes[0] - REF_BOX).max() <= BOX_TOL_PX

    k = pixel_intrinsics(np.array(body["intrinsics"]), H, W)
    assert abs(k[1, 1] - REF_FY) / REF_FY <= F_TOL_REL
    assert abs(k[0, 2] - REF_CX) <= C_TOL_PX
    assert abs(k[1, 2] - REF_CY) <= C_TOL_PX


def test_no_person_is_empty_200(client, image_bytes):
    r = post(client, image_bytes, bbox_thr="1.0")  # no score is > 1.0
    assert r.status_code == 200
    assert r.json()["boxes"] == []


def test_undecodable_is_400(client):
    assert post(client, b"not an image").status_code == 400


def test_bbox_thr_out_of_range_is_422(client, image_bytes):
    assert post(client, image_bytes, bbox_thr="1.5").status_code == 422
