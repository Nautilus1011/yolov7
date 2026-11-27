"""座標変換と IoU 計算（utils/general.py）のテスト."""

import numpy as np
import pytest
import torch

from utils.general import bbox_iou, box_iou, xywh2xyxy, xyxy2xywh


class TestCoordinateConversion:
    def test_xyxy2xywh_known_values(self) -> None:
        # 左上 (10, 20)、右下 (30, 60) の枠 → 中心 (20, 40)、幅 20、高さ 40
        boxes = torch.tensor([[10.0, 20.0, 30.0, 60.0]])
        expected = torch.tensor([[20.0, 40.0, 20.0, 40.0]])
        assert torch.allclose(xyxy2xywh(boxes), expected)

    def test_xywh2xyxy_known_values(self) -> None:
        boxes = torch.tensor([[20.0, 40.0, 20.0, 40.0]])
        expected = torch.tensor([[10.0, 20.0, 30.0, 60.0]])
        assert torch.allclose(xywh2xyxy(boxes), expected)

    def test_round_trip_returns_original(self) -> None:
        torch.manual_seed(0)
        xy1 = torch.rand(100, 2) * 100
        wh = torch.rand(100, 2) * 50 + 1
        boxes = torch.cat([xy1, xy1 + wh], dim=1)
        assert torch.allclose(xywh2xyxy(xyxy2xywh(boxes)), boxes, atol=1e-5)

    def test_numpy_input_returns_numpy_and_keeps_input(self) -> None:
        boxes = np.array([[10.0, 20.0, 30.0, 60.0]])
        original = boxes.copy()
        result = xyxy2xywh(boxes)
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, [[20.0, 40.0, 20.0, 40.0]])
        # 入力の配列は書き換えられない
        np.testing.assert_array_equal(boxes, original)


class TestBoxIou:
    def test_identical_boxes_have_iou_one(self) -> None:
        box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        assert box_iou(box, box).item() == pytest.approx(1.0)

    def test_disjoint_boxes_have_iou_zero(self) -> None:
        box1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        box2 = torch.tensor([[20.0, 20.0, 30.0, 30.0]])
        assert box_iou(box1, box2).item() == pytest.approx(0.0)

    def test_partial_overlap_matches_hand_calculation(self) -> None:
        # 重なり 5x10=50、和集合 100+100-50=150 → IoU = 1/3
        box1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        box2 = torch.tensor([[5.0, 0.0, 15.0, 10.0]])
        assert box_iou(box1, box2).item() == pytest.approx(1 / 3)

    def test_returns_pairwise_matrix(self) -> None:
        box1 = torch.rand(3, 2).repeat(1, 2) + torch.tensor([0.0, 0.0, 1.0, 1.0])
        box2 = torch.rand(5, 2).repeat(1, 2) + torch.tensor([0.0, 0.0, 1.0, 1.0])
        assert box_iou(box1, box2).shape == (3, 5)


class TestBboxIou:
    def test_matches_box_iou(self) -> None:
        box1 = torch.tensor([0.0, 0.0, 10.0, 10.0])
        box2 = torch.tensor([[5.0, 0.0, 15.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
        iou = bbox_iou(box1, box2)
        assert torch.allclose(iou, box_iou(box1[None], box2)[0], atol=1e-5)

    def test_xywh_format(self) -> None:
        # 中心形式で同じ枠を与えても結果は変わらない
        box1 = torch.tensor([5.0, 5.0, 10.0, 10.0])
        box2 = torch.tensor([[10.0, 5.0, 10.0, 10.0]])
        assert bbox_iou(box1, box2, x1y1x2y2=False).item() == pytest.approx(1 / 3, rel=1e-4)

    @pytest.mark.parametrize("variant", ["GIoU", "DIoU", "CIoU"])
    def test_variants_equal_one_for_identical_boxes(self, variant: str) -> None:
        box = torch.tensor([0.0, 0.0, 10.0, 10.0])
        iou = bbox_iou(box, box[None], **{variant: True})
        assert iou.item() == pytest.approx(1.0, abs=1e-4)

    def test_giou_is_negative_for_distant_boxes(self) -> None:
        # GIoU は離れた枠ほど小さく（負に）なる
        box1 = torch.tensor([0.0, 0.0, 10.0, 10.0])
        box2 = torch.tensor([[20.0, 0.0, 30.0, 10.0]])
        assert bbox_iou(box1, box2, GIoU=True).item() < 0
