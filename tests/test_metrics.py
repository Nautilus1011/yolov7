"""compute_ap（utils/metrics.py）のテスト."""

import numpy as np
import pytest

from utils.metrics import compute_ap


def test_perfect_detector_has_ap_one() -> None:
    ap, _, _ = compute_ap(np.array([1.0]), np.array([1.0]))
    assert ap == pytest.approx(1.0, abs=1e-6)


def test_ap_is_area_under_precision_recall_curve() -> None:
    # recall 0.5 までは precision 1.0、それ以降は検出なし → AP は約 0.5
    ap, _, _ = compute_ap(np.array([0.5]), np.array([1.0]))
    assert ap == pytest.approx(0.5, abs=0.02)


def test_precision_envelope_is_monotonic() -> None:
    recall = np.array([0.1, 0.4, 0.4, 0.8])
    precision = np.array([1.0, 0.5, 0.7, 0.3])
    _, mpre, _ = compute_ap(recall, precision)
    # 包絡線は recall が増えるにつれて単調に減少する
    assert np.all(np.diff(mpre) <= 0)


def test_ap_is_between_zero_and_one() -> None:
    rng = np.random.default_rng(0)
    recall = np.sort(rng.random(20))
    precision = rng.random(20)
    for v5_metric in (False, True):
        ap, _, _ = compute_ap(recall, precision, v5_metric=v5_metric)
        assert 0.0 <= ap <= 1.0
