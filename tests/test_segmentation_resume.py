"""Tests for resuming an interrupted training run."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from miai_segmentation.exceptions import SegmentationError
from miai_segmentation.three_d.train import TrainingConfig, train_model


def _batches() -> list[dict[str, torch.Tensor]]:
    label = torch.zeros(1, 1, 4, 4, 4)
    label[..., :2] = 1.0
    return [{"image": label * 2.0 - 1.0, "label": label}]


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Conv3d(1, 1, kernel_size=3, padding=1)


class _Loader:
    """Yield the same batch each epoch, optionally dying at a given epoch."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.fail_at = fail_at
        self.epochs = 0

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        self.epochs += 1
        if self.epochs == self.fail_at:
            raise KeyboardInterrupt
        return iter(_batches())


def _config(**overrides: object) -> TrainingConfig:
    settings: dict[str, object] = {"max_epochs": 4, "learning_rate": 1e-2, "resumable": True}
    return TrainingConfig.model_validate({**settings, **overrides})


def _weights(path: Path) -> torch.Tensor:
    state = torch.load(path / "training_state.pt", weights_only=True)
    return torch.cat([value.flatten() for value in state["model"].values()])


@pytest.mark.parametrize("cosine", [False, True])
def test_interrupted_run_resumes_to_the_uninterrupted_result(tmp_path: Path, cosine: bool) -> None:
    config = _config(cosine_annealing=cosine)
    train_model(_model(), _Loader(), _batches(), config, str(tmp_path / "full"))

    with pytest.raises(KeyboardInterrupt):
        train_model(_model(), _Loader(fail_at=3), _batches(), config, str(tmp_path / "cut"))
    loader = _Loader()
    train_model(_model(), loader, _batches(), config, str(tmp_path / "cut"))

    assert loader.epochs == 2
    torch.testing.assert_close(_weights(tmp_path / "cut"), _weights(tmp_path / "full"))


def test_finished_run_is_not_trained_again(tmp_path: Path) -> None:
    train_model(_model(), _Loader(), None, _config(), str(tmp_path))
    loader = _Loader()

    checkpoint = train_model(_model(), loader, None, _config(), str(tmp_path))

    assert loader.epochs == 0
    assert checkpoint.exists()


def test_early_stopped_run_stays_stopped(tmp_path: Path) -> None:
    config = _config(max_epochs=10, learning_rate=0.0, early_stopping_patience=2)
    train_model(_model(), _Loader(), _batches(), config, str(tmp_path))
    loader = _Loader()

    train_model(_model(), loader, _batches(), config, str(tmp_path))

    assert loader.epochs == 0


def test_changed_settings_refuse_to_resume(tmp_path: Path) -> None:
    train_model(_model(), _Loader(), None, _config(), str(tmp_path))

    with pytest.raises(SegmentationError, match="different training settings"):
        train_model(_model(), _Loader(), None, _config(learning_rate=1e-3), str(tmp_path))


def test_no_state_file_unless_resumable(tmp_path: Path) -> None:
    train_model(_model(), _Loader(), None, _config(resumable=False), str(tmp_path))

    assert not (tmp_path / "training_state.pt").exists()
