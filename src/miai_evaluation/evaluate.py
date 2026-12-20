"""Evaluate segmentation predictions against ground truth on disk."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict, cast

import SimpleITK as sitk
import torch

from miai_core.io import write_json
from miai_core.logging import get_logger
from miai_core.typing import JSONDict
from miai_evaluation.exceptions import EvaluationError
from miai_evaluation.metrics import MetricsConfig, compute_case_metrics

logger = get_logger(__name__)


class EvaluationReport(TypedDict):
    """The structure :func:`evaluate_predictions` returns.

    A plain ``dict[str, object]`` return type would force every caller
    (including tests) to ``cast`` or re-check types before indexing
    into ``"mean"``/``"per_case"``, since ``object`` values aren't
    further indexable under mypy. This ``TypedDict`` documents the
    real, stable shape instead.
    """

    per_case: list[dict[str, object]]
    mean: dict[str, float]
    non_finite_dropped: dict[str, int]


def _finite_mean(values: list[float]) -> tuple[float, int]:
    """Average ``values``, skipping non-finite (``NaN``/``inf``) entries.

    :func:`~miai_evaluation.metrics.compute_case_metrics` documents two
    distinct non-finite conventions it can return per case/class: ``NaN``
    when neither prediction nor ground truth has any matching voxels
    (an undefined comparison -- MONAI's own convention), and, since MONAI
    1.6.2, ``+inf`` for ``hausdorff_distance*`` when exactly one side is
    empty (a real, maximally-bad surface distance, not an error). A plain
    ``sum(values) / len(values)`` silently poisons the whole average with
    either: one ``NaN`` case makes every case's contribution vanish into
    ``NaN``, and one ``inf`` case drowns out every other (finite) case's
    signal into ``inf``. Averaging over only the finite values keeps the
    aggregate meaningful for a mix of ordinary and
    degenerate/fully-missed cases, which is the common situation this
    function exists to summarize -- most LOPO/k-fold folds have at least
    one hard case.

    Args:
        values: One value per case (or per fold/group, depending on the
            caller), already computed by
            :func:`~miai_evaluation.metrics.compute_case_metrics`.

    Returns:
        ``(mean, dropped)``: the mean of the finite values, and how many
        entries were skipped for being non-finite. ``mean`` is ``NaN``
        when every value is non-finite (no finite values to average),
        matching ``compute_case_metrics``'s own "undefined" convention
        rather than inventing a different sentinel.
    """
    finite = [value for value in values if math.isfinite(value)]
    dropped = len(values) - len(finite)
    if not finite:
        return math.nan, dropped
    return sum(finite) / len(finite), dropped


def _load_mask(path: str) -> torch.Tensor:
    array = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    return torch.as_tensor(array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def evaluate_predictions(
    prediction_paths: list[str],
    ground_truth_paths: list[str],
    config: MetricsConfig,
    output_path: str | None = None,
) -> EvaluationReport:
    """Score predictions against ground truth and aggregate metrics.

    Reads each prediction/ground-truth pair from disk via SimpleITK
    (consistent with the rest of MIAI's image I/O -- see
    :class:`~miai_transforms.sitk_transforms.LoadImageSitkd` and
    :func:`miai_segmentation.three_d.infer.run_inference`), scores it with
    :func:`miai_evaluation.metrics.compute_case_metrics`, and averages
    across cases.

    Args:
        prediction_paths: One prediction NIfTI per case (e.g. from
            :func:`miai_segmentation.three_d.infer.run_inference`).
        ground_truth_paths: One ground truth label NIfTI per case, in
            the same order as ``prediction_paths``.
        config: Which metrics to compute.
        output_path: If given, the returned report is also written
            here as JSON.

    Returns:
        A dict with ``"per_case"`` (a list of per-case metric dicts,
        each including a ``"case"`` key naming the prediction file),
        ``"mean"`` (metric name -> average across cases, skipping any
        non-finite ``NaN``/``inf`` per-case value for that metric
        rather than letting it poison the whole average -- see
        :func:`_finite_mean`), and ``"non_finite_dropped"`` (metric
        name -> how many cases were skipped for that metric; ``0`` for
        any metric where every case was finite).

    Raises:
        EvaluationError: If ``prediction_paths`` and
            ``ground_truth_paths`` have different lengths, or either is
            empty.
    """
    if len(prediction_paths) != len(ground_truth_paths):
        raise EvaluationError(
            f"prediction_paths has {len(prediction_paths)} entries but "
            f"ground_truth_paths has {len(ground_truth_paths)}; they must be aligned "
            "one ground truth per prediction."
        )
    if not prediction_paths:
        raise EvaluationError("prediction_paths is empty; nothing to evaluate.")

    per_case: list[dict[str, object]] = []
    all_metrics: list[dict[str, float]] = []
    for pred_path, gt_path in zip(prediction_paths, ground_truth_paths, strict=True):
        prediction = _load_mask(pred_path)
        ground_truth = _load_mask(gt_path)
        case_metrics = compute_case_metrics(prediction, ground_truth, config)
        all_metrics.append(case_metrics)
        per_case.append({"case": Path(pred_path).name, **case_metrics})
        logger.info("Metrics for %s: %s", pred_path, case_metrics)

    metric_names = list(all_metrics[0])
    mean_metrics: dict[str, float] = {}
    non_finite_dropped: dict[str, int] = {}
    for name in metric_names:
        mean_value, dropped = _finite_mean([m[name] for m in all_metrics])
        mean_metrics[name] = mean_value
        non_finite_dropped[name] = dropped
        if dropped:
            affected_cases = [
                case["case"]
                for case, metrics_for_case in zip(per_case, all_metrics, strict=True)
                if not math.isfinite(metrics_for_case[name])
            ]
            logger.warning(
                "%d/%d cases had a non-finite %r (NaN/inf) and were excluded from its "
                "mean; affected cases: %s",
                dropped,
                len(all_metrics),
                name,
                affected_cases,
            )

    report: EvaluationReport = {
        "per_case": per_case,
        "mean": mean_metrics,
        "non_finite_dropped": non_finite_dropped,
    }

    if output_path is not None:
        # write_json expects a plain JSONDict (dict[str, Any]); mypy
        # doesn't consider a TypedDict assignable to that even though
        # it's the same dict at runtime, since TypedDict is checked
        # structurally rather than as a dict[str, V] subtype.
        write_json(cast(JSONDict, report), output_path)

    return report
