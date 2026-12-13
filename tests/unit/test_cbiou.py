"""Unit tests for C-BIoU, Size-Ratio Guard, and finite Hungarian matching."""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment as scipy_linear_sum_assignment

import tracking.sct.cbiou as cbiou_mod
from tracking.sct.cbiou import (
    _DISALLOWED_COST,
    compute_biou_matrix,
    compute_iou_matrix,
    compute_size_ratio_rejection,
    linear_match,
)


def test_biou_preserves_center_matches_iou_at_zero_and_links_disjoint_boxes() -> None:
    boxes_a = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [10.5, 20.5, 30.5, 40.5],
        ],
        dtype=np.float64,
    )
    boxes_b = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [10.0, 0.0, 30.0, 20.0],
            [32.0, 0.0, 52.0, 20.0],
        ],
        dtype=np.float64,
    )

    iou = compute_iou_matrix(boxes_a, boxes_b)
    biou_zero = compute_biou_matrix(boxes_a, boxes_b, beta=0.0)
    assert iou.shape == (2, 3)
    assert np.allclose(biou_zero, iou, atol=1e-12)
    assert iou[0, 0] == pytest.approx(1.0)
    # 10x20 overlap over (400 + 400 - 200) = 600 -> 1/3
    assert iou[0, 1] == pytest.approx(1.0 / 3.0)
    assert iou[0, 2] == pytest.approx(0.0)

    # Disjoint 20x20 boxes with 12 px horizontal gap (centers at 10 and 42):
    # w^beta = 20 * (1 + 0.85) = 37 -> overlap = 37 - 32 = 5 -> BIoU = 5 / (74 - 5) = 5 / 69
    a_single = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float64)
    b_gap12 = np.array([[32.0, 0.0, 52.0, 20.0]], dtype=np.float64)
    assert compute_iou_matrix(a_single, b_gap12)[0, 0] == pytest.approx(0.0)
    biou_gap12 = compute_biou_matrix(a_single, b_gap12, beta=0.85)
    assert biou_gap12[0, 0] == pytest.approx(5.0 / 69.0)
    assert biou_gap12[0, 0] > 0.0

    # Disjoint 20x20 boxes with 4 px gap & 40x40 boxes with 12 px gap both exceed 0.15 at beta=0.85
    b_gap4 = np.array([[24.0, 0.0, 44.0, 20.0]], dtype=np.float64)
    biou_gap4 = compute_biou_matrix(a_single, b_gap4, beta=0.85)
    assert compute_iou_matrix(a_single, b_gap4)[0, 0] == pytest.approx(0.0)
    assert biou_gap4[0, 0] == pytest.approx(13.0 / 61.0)
    assert biou_gap4[0, 0] > 0.15

    a_40 = np.array([[0.0, 0.0, 40.0, 40.0]], dtype=np.float64)
    b_40_gap12 = np.array([[52.0, 0.0, 92.0, 40.0]], dtype=np.float64)
    assert compute_iou_matrix(a_40, b_40_gap12)[0, 0] == pytest.approx(0.0)
    biou_40_gap12 = compute_biou_matrix(a_40, b_40_gap12, beta=0.85)
    assert biou_40_gap12[0, 0] == pytest.approx(22.0 / 126.0)
    assert biou_40_gap12[0, 0] > 0.15

    # Center preservation without image-boundary clipping at x < 0:
    # Shifting B symmetrically across x=0 (-24 vs +24 around [0, 0, 20, 20]) yields identical BIoU.
    b_neg_gap4 = np.array([[-24.0, 0.0, -4.0, 20.0]], dtype=np.float64)
    biou_neg = compute_biou_matrix(a_single, b_neg_gap4, beta=0.85)
    assert biou_neg[0, 0] == pytest.approx(biou_gap4[0, 0])

    # linear_match links disjoint boxes when beta=0.85
    matched, unmatched_r, unmatched_c = linear_match(
        a_40,
        b_40_gap12,
        beta=0.85,
        min_biou=0.15,
        size_ratio_max=2.5,
    )
    assert matched == [(0, 0)]
    assert unmatched_r == []
    assert unmatched_c == []


def test_biou_handles_zero_area_and_inverted_boxes_without_nan() -> None:
    degenerate = np.array(
        [
            [10.0, 10.0, 10.0, 30.0],  # zero width
            [10.0, 10.0, 30.0, 10.0],  # zero height
            [15.0, 15.0, 15.0, 15.0],  # zero width and height
            [30.0, 30.0, 10.0, 10.0],  # inverted both axes
            [30.0, 10.0, 10.0, 30.0],  # inverted x only
            [10.0, 30.0, 30.0, 10.0],  # inverted y only
        ],
        dtype=np.float64,
    )
    valid = np.array(
        [
            [0.0, 0.0, 50.0, 50.0],
            [10.0, 10.0, 10.0, 30.0],
        ],
        dtype=np.float64,
    )

    for beta in (0.0, 0.85):
        iou_mat = compute_biou_matrix(degenerate, valid, beta=beta)
        assert iou_mat.shape == (6, 2)
        assert np.isfinite(iou_mat).all()
        assert np.array_equal(iou_mat, np.zeros((6, 2), dtype=np.float64))

        self_mat = compute_biou_matrix(degenerate, degenerate, beta=beta)
        assert self_mat.shape == (6, 6)
        assert np.isfinite(self_mat).all()
        assert np.array_equal(self_mat, np.zeros((6, 6), dtype=np.float64))

    iou_direct = compute_iou_matrix(degenerate, valid)
    assert np.isfinite(iou_direct).all()
    assert np.array_equal(iou_direct, np.zeros((6, 2), dtype=np.float64))

    matched, unmatched_r, unmatched_c = linear_match(
        degenerate, valid, beta=0.85, min_biou=0.15, size_ratio_max=2.5
    )
    assert matched == []
    assert unmatched_r == [0, 1, 2, 3, 4, 5]
    assert unmatched_c == [0, 1]


def test_size_ratio_guard_rejects_excessive_scale_and_validates_bounds() -> None:
    box_20x20 = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float64)
    # Concentric 60x20 -> IoU=1/3, BIoU > 0.3, w ratio = 3.0 > 2.5
    box_60x20 = np.array([[-20.0, 0.0, 40.0, 20.0]], dtype=np.float64)
    # Concentric 20x60 -> h ratio = 3.0 > 2.5
    box_20x60 = np.array([[0.0, -20.0, 20.0, 40.0]], dtype=np.float64)
    # Boundary 50x20 -> w ratio = 2.5 (allowed) and 51x20 -> 2.55 (rejected)
    box_50x20 = np.array([[-15.0, 0.0, 35.0, 20.0]], dtype=np.float64)
    box_51x20 = np.array([[-15.5, 0.0, 35.5, 20.0]], dtype=np.float64)

    assert compute_biou_matrix(box_20x20, box_60x20, beta=0.85)[0, 0] > 0.20
    assert compute_size_ratio_rejection(box_20x20, box_60x20, 2.5).tolist() == [[True]]
    assert compute_size_ratio_rejection(box_60x20, box_20x20, 2.5).tolist() == [[True]]
    assert compute_size_ratio_rejection(box_20x20, box_20x60, 2.5).tolist() == [[True]]
    assert compute_size_ratio_rejection(box_20x20, box_50x20, 2.5).tolist() == [[False]]
    assert compute_size_ratio_rejection(box_20x20, box_51x20, 2.5).tolist() == [[True]]

    matched, unmatched_r, unmatched_c = linear_match(
        box_20x20, box_60x20, beta=0.85, min_biou=0.15, size_ratio_max=2.5
    )
    assert matched == []
    assert unmatched_r == [0]
    assert unmatched_c == [0]

    # size_ratio_max=None (or <= 0) disables the guard
    assert compute_size_ratio_rejection(box_20x20, box_60x20, None).tolist() == [[False]]
    assert compute_size_ratio_rejection(box_20x20, box_60x20, 0.0).tolist() == [[False]]
    matched_none, ur_none, uc_none = linear_match(
        box_20x20, box_60x20, beta=0.85, min_biou=0.15, size_ratio_max=None
    )
    assert matched_none == [(0, 0)]
    assert ur_none == []
    assert uc_none == []

    # Invalid size_ratio_max in (0.0, 1.0) or non-finite
    for bad_ratio in (0.5, 0.99, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            compute_size_ratio_rejection(box_20x20, box_60x20, bad_ratio)
        with pytest.raises(ValueError):
            linear_match(box_20x20, box_60x20, size_ratio_max=bad_ratio)

    # Boolean type misuse rejected explicitly with TypeError
    for bad_bool in (True, False):
        with pytest.raises(TypeError):
            compute_size_ratio_rejection(box_20x20, box_60x20, bad_bool)
        with pytest.raises(TypeError):
            compute_biou_matrix(box_20x20, box_60x20, beta=bad_bool)
        with pytest.raises(TypeError):
            linear_match(box_20x20, box_60x20, min_biou=bad_bool)

    # Invalid beta
    for bad_beta in (-0.01, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            compute_biou_matrix(box_20x20, box_60x20, beta=bad_beta)
        with pytest.raises(ValueError):
            linear_match(box_20x20, box_60x20, beta=bad_beta)

    # Invalid min_biou
    for bad_min_biou in (0.0, -0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            linear_match(box_20x20, box_60x20, min_biou=bad_min_biou)

    # Invalid box shapes and non-finite coordinates (even paired with empty (0, 4))
    empty = np.zeros((0, 4), dtype=np.float64)
    for bad_boxes in (
        np.zeros((4,), dtype=np.float64),
        np.zeros((0,), dtype=np.float64),
        np.zeros((2, 3), dtype=np.float64),
        np.zeros((1, 2, 4), dtype=np.float64),
        np.array([[0.0, 0.0, np.nan, 10.0]], dtype=np.float64),
        np.array([[0.0, 0.0, np.inf, 10.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            compute_iou_matrix(bad_boxes, box_20x20)
        with pytest.raises(ValueError):
            compute_biou_matrix(empty, bad_boxes, beta=0.5)
        with pytest.raises(ValueError):
            compute_size_ratio_rejection(bad_boxes, empty, 2.5)
        with pytest.raises(ValueError):
            linear_match(bad_boxes, empty)


def test_linear_match_empty_inputs_and_no_inf_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = np.zeros((0, 4), dtype=np.float64)
    two_boxes = np.array(
        [[0.0, 0.0, 20.0, 20.0], [100.0, 100.0, 120.0, 120.0]],
        dtype=np.float64,
    )

    assert linear_match(empty, two_boxes) == ([], [], [0, 1])
    assert linear_match(two_boxes, empty) == ([], [0, 1], [])
    assert linear_match(empty, empty) == ([], [], [])

    iou_empty = compute_iou_matrix(empty, two_boxes)
    assert iou_empty.shape == (0, 2)

    captured_costs: list[np.ndarray] = []

    def _spy_linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        captured_costs.append(cost_matrix.copy())
        return scipy_linear_sum_assignment(cost_matrix)

    monkeypatch.setattr(cbiou_mod, "linear_sum_assignment", _spy_linear_sum_assignment)

    # Disjoint (2, 4) vs (2, 4)
    disjoint_b = np.array(
        [[200.0, 200.0, 220.0, 220.0], [300.0, 300.0, 320.0, 320.0]],
        dtype=np.float64,
    )
    matched, unmatched_r, unmatched_c = linear_match(
        two_boxes, disjoint_b, beta=0.5, min_biou=0.20, size_ratio_max=2.5
    )
    assert matched == []
    assert unmatched_r == [0, 1]
    assert unmatched_c == [0, 1]
    assert len(captured_costs) == 1
    assert np.isfinite(captured_costs[0]).all()
    assert np.all(captured_costs[0] == _DISALLOWED_COST)

    # Mixed valid + disallowed matrix checks finite cost & strict post-filtering
    boxes_a = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [100.0, 100.0, 120.0, 120.0],
            [200.0, 200.0, 220.0, 220.0],
        ],
        dtype=np.float64,
    )
    boxes_b = np.array(
        [
            [100.0, 100.0, 120.0, 120.0],  # exact match with row 1
            [180.0, 200.0, 240.0, 220.0],  # concentric 60x20 with row 2 -> size-ratio rejected
        ],
        dtype=np.float64,
    )
    matched_mix, ur_mix, uc_mix = linear_match(
        boxes_a, boxes_b, beta=0.85, min_biou=0.20, size_ratio_max=2.5
    )
    assert matched_mix == [(1, 0)]
    assert ur_mix == [0, 2]
    assert uc_mix == [1]
    assert all(isinstance(r, int) and isinstance(c, int) for r, c in matched_mix)
    assert all(isinstance(r, int) for r in ur_mix)
    assert all(isinstance(c, int) for c in uc_mix)

    cost_mix = captured_costs[-1]
    assert np.isfinite(cost_mix).all()
    assert cost_mix[1, 0] == pytest.approx(0.0)
    assert cost_mix[2, 1] == _DISALLOWED_COST

    # Verify strict filtering by not invalid_mask[r, c] even if solver assigns a disallowed pair
    def _forced_invalid_solver(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert np.isfinite(cost_matrix).all()
        return np.array([0, 1]), np.array([0, 1])

    monkeypatch.setattr(cbiou_mod, "linear_sum_assignment", _forced_invalid_solver)
    matched_forced, ur_forced, uc_forced = linear_match(
        two_boxes, disjoint_b, beta=0.0, min_biou=0.20, size_ratio_max=2.5
    )
    assert matched_forced == []
    assert ur_forced == [0, 1]
    assert uc_forced == [0, 1]


def test_cbiou_rejects_boolean_arrays_scalars_and_mixed_sequences() -> None:
    valid = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float64)
    bad_box_inputs: list[Any] = [
        np.array(True),
        np.array(False),
        np.ones((1, 4), dtype=bool),
        [[10.0, 20.0, True, 40.0]],
        [[10.0, 20.0, np.bool_(False), 40.0]],
        [[10.0, 20.0, np.array(True), 40.0]],
        np.array([[10.0, 20.0, True, 40.0]], dtype=object),
    ]
    for bad in bad_box_inputs:
        with pytest.raises(TypeError):
            compute_iou_matrix(bad, valid)
        with pytest.raises(TypeError):
            compute_biou_matrix(valid, bad, beta=0.5)
        with pytest.raises(TypeError):
            compute_size_ratio_rejection(bad, valid, 2.5)
        with pytest.raises(TypeError):
            linear_match(valid, bad)

    for bad_scalar in (np.array(True), np.array(False), np.array(True, dtype=object)):
        with pytest.raises(TypeError):
            compute_biou_matrix(valid, valid, beta=bad_scalar)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            compute_size_ratio_rejection(valid, valid, bad_scalar)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            linear_match(valid, valid, min_biou=bad_scalar)  # type: ignore[arg-type]


def test_cbiou_extreme_finite_coordinates_without_overflow_or_warnings() -> None:
    extreme_cases = [
        np.array([[0.0, 0.0, 1e200, 1e200]], dtype=np.float64),
        np.array([[0.0, 0.0, 1e308, 1e308]], dtype=np.float64),
        np.array([[1e308, 1e308, 1.5e308, 1.5e308]], dtype=np.float64),
        np.array([[-1e308, -1e308, 1e308, 1e308]], dtype=np.float64),
    ]
    zero_box = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for arr in extreme_cases:
            iou = compute_iou_matrix(arr, arr)
            assert iou.shape == (1, 1)
            assert np.isfinite(iou).all()
            assert iou[0, 0] == pytest.approx(1.0)

            for beta in (0.5, 0.85, 2.0):
                biou = compute_biou_matrix(arr, arr, beta=beta)
                assert biou.shape == (1, 1)
                assert np.isfinite(biou).all()
                assert biou[0, 0] == pytest.approx(1.0)

            assert compute_size_ratio_rejection(arr, arr, 2.5).tolist() == [[False]]
            assert compute_size_ratio_rejection(arr, zero_box, 2.5).tolist() == [[True]]

            matched, ur, uc = linear_match(arr, arr, beta=0.85, min_biou=0.20, size_ratio_max=2.5)
            assert matched == [(0, 0)]
            assert ur == []
            assert uc == []

        mixed = np.array([[0.0, 0.0, 1e200, 1e200], [0.0, 0.0, 20.0, 20.0]], dtype=np.float64)
        mixed_iou = compute_iou_matrix(mixed, mixed)
        assert np.allclose(mixed_iou, np.eye(2, dtype=np.float64))
        mixed_biou = compute_biou_matrix(mixed, mixed, beta=0.85)
        assert np.allclose(np.diag(mixed_biou), [1.0, 1.0])


def test_cbiou_strict_ast_import_allowlist() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    source = (repo_root / "tracking" / "sct" / "cbiou.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots <= {
        "__future__",
        "collections",
        "cv_edge_sdk",
        "math",
        "numpy",
        "scipy",
        "typing",
    }
