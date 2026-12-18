import pickle
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import main
import train_model


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], [52, 32]),
        (["--min_positive_samples", "99"], [52, 11, 32]),
        (["--min_positive_samples", "101"], [52]),
    ],
)
def test_training_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args, expected
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(train_model.common_folders, "BASE_FOLD", f"{tmp_path}/")
    models = tmp_path / "models"
    for split, labels in [
        ("train", [11] * 99 + [32] * 100 + [52] * 5),
        ("test", [11, 32, 52]),
    ]:
        (tmp_path / f"{split}_all.pickle").write_bytes(
            pickle.dumps({"targets": labels, "distances": [None] * len(labels)})
        )
    fit = Mock()
    monkeypatch.setattr(train_model, "train_atomtype_model", fit)
    with patch.object(train_model, "print_model_summary"):
        main.main(["retrain", "--model_fold", str(models), *args])
    assert [call.args[2] for call in fit.call_args_list] == expected
    if not args:
        fit.reset_mock()
        (models / "weights_Car.h5").touch()
        with pytest.raises(ValueError, match="skipped type Car"):
            train_model.train_all_models(model_fold=str(models))
        fit.assert_not_called()


def test_invalid_training_threshold():
    with pytest.raises(SystemExit) as error:
        main.main(["retrain", "--min_positive_samples", "0"])
    assert error.value.code == 2
