"""Tests for miai_evaluation.evaluate."""

import json
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import SimpleITK as sitk

from conftest import make_synthetic_volume_pair
from miai_evaluation.evaluate import evaluate_predictions
from miai_evaluation.exceptions import EvaluationError
from miai_evaluation.metrics import MetricsConfig


def _write_empty_volume(directory: Path, *, name: str, size: tuple[int, int, int]) -> Path:
    """Write an all-zero (no foreground) label NIfTI, for a "missed" case."""
    image = sitk.GetImageFromArray(np.zeros(size, dtype=np.float32))
    path = directory / f"{name}.nii.gz"
    sitk.WriteImage(image, str(path))
    return path


def test_evaluate_predictions_perfect_match_when_prediction_equals_ground_truth(
    tmp_path: Path,
) -> None:
    _, label_path = make_synthetic_volume_pair(tmp_path, name="case0")

    report = evaluate_predictions([str(label_path)], [str(label_path)], MetricsConfig())

    assert report["mean"]["dice"] == pytest.approx(1.0)
    assert report["mean"]["hausdorff_distance"] == pytest.approx(0.0)
    assert len(report["per_case"]) == 1
    assert report["per_case"][0]["case"] == label_path.name
    # No non-finite values anywhere in the ordinary case: every metric's
    # drop count reads 0, not just absent.
    assert report["non_finite_dropped"] == {"dice": 0, "hausdorff_distance": 0}


def test_evaluate_predictions_mean_skips_a_case_with_inf_hausdorff(tmp_path: Path) -> None:
    """One case with a fully-missed prediction (one side empty, the
    other not) gives that case an ``inf`` ``hausdorff_distance`` (MONAI
    1.6.2+'s convention). The aggregate mean must skip it rather than
    come out ``inf`` for every case's sake, since a sum()/len() mean
    would silently poison the whole metric the moment any single case
    hits this edge -- exactly the regression this test pins down."""
    _, good_label = make_synthetic_volume_pair(tmp_path, name="good")
    missed_prediction = _write_empty_volume(tmp_path, name="missed_pred", size=(16, 16, 16))

    report = evaluate_predictions(
        [str(good_label), str(missed_prediction)],
        [str(good_label), str(good_label)],
        MetricsConfig(),
    )

    per_case_hausdorff = [cast(float, case["hausdorff_distance"]) for case in report["per_case"]]
    assert math.isfinite(per_case_hausdorff[0])
    assert math.isinf(per_case_hausdorff[1])
    # The mean is the finite case's own value, not inf and not an
    # average that inf would otherwise dominate.
    assert report["mean"]["hausdorff_distance"] == pytest.approx(per_case_hausdorff[0])
    assert report["non_finite_dropped"]["hausdorff_distance"] == 1
    # dice stays finite for the missed case (0.0, no overlap) and isn't
    # dropped at all -- only the metric that actually went non-finite is.
    assert report["non_finite_dropped"]["dice"] == 0


def test_evaluate_predictions_mean_is_nan_when_every_case_is_non_finite(tmp_path: Path) -> None:
    """If every case is non-finite for a metric, there is no finite
    value left to average -- the mean reads NaN (compute_case_metrics'
    own "undefined" convention for sensitivity when the ground truth
    has no positive voxels to recall: 0/0), not some other sentinel,
    and every case is reported dropped.

    Note this isn't true of every metric for a both-empty case:
    ``dice``/``hausdorff_distance`` both resolve to a defined ``0.0``
    here (MONAI's own ``ignore_empty``/``get_not_nans=False``
    convention), so ``sensitivity`` is used instead, which has no such
    built-in fallback.
    """
    both_empty_a = _write_empty_volume(tmp_path, name="empty_a", size=(16, 16, 16))
    both_empty_b = _write_empty_volume(tmp_path, name="empty_b", size=(16, 16, 16))

    report = evaluate_predictions(
        [str(both_empty_a)],
        [str(both_empty_b)],
        MetricsConfig(include_sensitivity=True),
    )

    assert math.isnan(cast(float, report["per_case"][0]["sensitivity"]))
    assert math.isnan(report["mean"]["sensitivity"])
    assert report["non_finite_dropped"]["sensitivity"] == 1
    # dice/hausdorff_distance are unaffected -- both resolve to a
    # defined 0.0 for this same both-empty case, nothing to drop.
    assert report["non_finite_dropped"]["dice"] == 0
    assert report["non_finite_dropped"]["hausdorff_distance"] == 0


def test_evaluate_predictions_writes_report_to_disk(tmp_path: Path) -> None:
    _, label_path = make_synthetic_volume_pair(tmp_path, name="case0")
    output_path = tmp_path / "report.json"

    evaluate_predictions([str(label_path)], [str(label_path)], MetricsConfig(), str(output_path))

    assert output_path.exists()
    saved = json.loads(output_path.read_text())
    assert saved["mean"]["dice"] == pytest.approx(1.0)


def test_evaluate_predictions_mismatched_lengths_raises(tmp_path: Path) -> None:
    _, label_path = make_synthetic_volume_pair(tmp_path, name="case0")

    with pytest.raises(EvaluationError):
        evaluate_predictions([str(label_path), str(label_path)], [str(label_path)], MetricsConfig())


def test_evaluate_predictions_empty_raises() -> None:
    with pytest.raises(EvaluationError):
        evaluate_predictions([], [], MetricsConfig())
