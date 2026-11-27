"""non_max_suppression（utils/general.py）のテスト.

モデルの出力と同じ形式 (バッチ, 候補数, 5 + クラス数) のテンソルを手で作って確かめる.
各候補は [中心x, 中心y, 幅, 高さ, 物体らしさ, クラス0の確率, クラス1の確率, ...].
"""

import pytest
import torch

from utils.general import non_max_suppression


def make_prediction(rows: list[list[float]]) -> torch.Tensor:
    return torch.tensor([rows])


def test_overlapping_boxes_are_merged_into_one() -> None:
    prediction = make_prediction(
        [
            [50.0, 50.0, 20.0, 20.0, 0.9, 1.0, 0.0],  # 信頼度が高い
            [51.0, 51.0, 20.0, 20.0, 0.8, 1.0, 0.0],  # ほぼ同じ位置・同じクラス
        ]
    )
    (detections,) = non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45)
    assert detections.shape == (1, 6)
    # 残るのは信頼度が高いほう
    assert detections[0, 4].item() == pytest.approx(0.9)


def test_low_confidence_boxes_are_removed() -> None:
    prediction = make_prediction(
        [
            [50.0, 50.0, 20.0, 20.0, 0.9, 1.0, 0.0],
            [150.0, 150.0, 20.0, 20.0, 0.1, 1.0, 0.0],  # conf_thres 未満
        ]
    )
    (detections,) = non_max_suppression(prediction, conf_thres=0.25)
    assert detections.shape[0] == 1


def test_distant_boxes_are_kept() -> None:
    prediction = make_prediction(
        [
            [50.0, 50.0, 20.0, 20.0, 0.9, 1.0, 0.0],
            [150.0, 150.0, 20.0, 20.0, 0.8, 1.0, 0.0],
        ]
    )
    (detections,) = non_max_suppression(prediction)
    assert detections.shape[0] == 2


def test_overlapping_boxes_of_different_classes_are_kept() -> None:
    prediction = make_prediction(
        [
            [50.0, 50.0, 20.0, 20.0, 0.9, 1.0, 0.0],  # クラス 0
            [51.0, 51.0, 20.0, 20.0, 0.8, 0.0, 1.0],  # クラス 1
        ]
    )
    (detections,) = non_max_suppression(prediction)
    assert sorted(detections[:, 5].tolist()) == [0.0, 1.0]
    # agnostic=True ならクラスを区別せずにまとめる
    (agnostic,) = non_max_suppression(prediction, agnostic=True)
    assert agnostic.shape[0] == 1


def test_output_is_xyxy_format() -> None:
    prediction = make_prediction([[50.0, 50.0, 20.0, 40.0, 0.9, 1.0, 0.0]])
    (detections,) = non_max_suppression(prediction)
    assert detections[0, :4].tolist() == [40.0, 30.0, 60.0, 70.0]


def test_returns_one_tensor_per_image() -> None:
    prediction = torch.zeros(3, 10, 7)  # 3 枚、すべて信頼度 0
    output = non_max_suppression(prediction)
    assert len(output) == 3
    assert all(o.shape == (0, 6) for o in output)
