"""YOLOv7-tiny のモデル構築と順伝播のテスト（学習済みの重みは使わない）."""

from pathlib import Path

import pytest
import torch

from models.yolo import Model

CFG = Path(__file__).resolve().parents[1] / "cfg" / "training" / "yolov7-tiny.yaml"
NUM_CLASSES = 80
NUM_ANCHORS = 3
STRIDES = (8, 16, 32)


@pytest.fixture(scope="module")
def model() -> Model:
    torch.manual_seed(0)
    return Model(str(CFG), ch=3, nc=NUM_CLASSES)


@pytest.mark.parametrize("size", [64, 128])
def test_inference_output_shape(model: Model, size: int) -> None:
    model.eval()
    with torch.no_grad():
        pred, _ = model(torch.zeros(1, 3, size, size))
    # 3 つの解像度 × 3 アンカーぶんの候補が並ぶ
    num_candidates = sum(NUM_ANCHORS * (size // s) ** 2 for s in STRIDES)
    assert pred.shape == (1, num_candidates, 5 + NUM_CLASSES)


def test_training_output_shapes(model: Model) -> None:
    model.train()
    outputs = model(torch.zeros(2, 3, 64, 64))
    assert [tuple(o.shape) for o in outputs] == [
        (2, NUM_ANCHORS, 64 // s, 64 // s, 5 + NUM_CLASSES) for s in STRIDES
    ]


def test_stride_is_detected_from_config(model: Model) -> None:
    assert model.stride.tolist() == list(STRIDES)


def test_number_of_classes_can_be_changed() -> None:
    small = Model(str(CFG), ch=3, nc=2).eval()
    with torch.no_grad():
        pred, _ = small(torch.zeros(1, 3, 64, 64))
    assert pred.shape[-1] == 5 + 2
