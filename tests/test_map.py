"""Exercise the CLI with synthetic coordinates and temporary, untrained weights."""

import pickle
from pathlib import Path

import mrcfile
import numpy as np
import pytest

import preprocess
from main import main
from train_model import create_model
from visualise import PDBPredictor


@pytest.fixture
def protein(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.pdb"
    path.write_text(
        "ATOM      1  N   ALA A   1       1.100   0.000   0.000  1.00 20.00           N\n"
        "ATOM      2  CA  ALA A   1       0.000   1.200   0.000  1.00 20.00           C\n"
        "ATOM      3  C   ALA A   1       0.000   0.000   1.300  1.00 20.00           C\n"
        "ATOM      4  O   ALA A   1       1.500   0.000   1.400  1.00 20.00           O\n"
        "END\n"
    )
    return path


def test_map_round_trip(tmp_path: Path, protein: Path) -> None:
    model = create_model()
    # Make class zero distinguishable from its complement at every voxel.
    layer = model.get_layer("output")
    kernel, bias = layer.get_weights()
    layer.set_weights([np.zeros_like(kernel), np.array([1.0, 0.0], dtype=bias.dtype)])
    model.save_weights(str(tmp_path / "weights_Car.h5"))
    output = tmp_path / "maps" / "test"
    main(
        [
            "map",
            "--prot_path",
            str(protein),
            "--model_fold",
            str(tmp_path),
            "--map_fold",
            str(output),
            "--threads",
            "1",
            "--map_types",
            "Car",
            "--resolution",
            "1",
            "--range",
            "0.75",
            "1.5",
            "2",
        ]
    )
    with mrcfile.open(output / "Car_maps.mrc") as mrc:
        assert mrc.data.shape == (2, 3, 4)
        assert mrc.data.dtype == np.int16
        np.testing.assert_array_equal(mrc.data, 73)
        assert mrc.voxel_size.tolist() == (1, 1, 1)
        assert mrc.header.origin.tolist() == (-0.75, -1.5, -2)
        assert (mrc.header.mapc, mrc.header.mapr, mrc.header.maps) == (3, 2, 1)


@pytest.mark.parametrize("flag,value", [("--threads", "0"), ("--resolution", "nan")])
def test_bad_grid(flag: str, value: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["map", "--prot_path", "absent.pdb", flag, value])
    assert exc.value.code == 2
    assert "positive and finite" in capsys.readouterr().err


def test_missing_weights(
    tmp_path: Path, protein: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["map", "--prot_path", str(protein), "--model_fold", str(tmp_path)])
    assert exc.value.code == 2
    assert "weights_<atom_type>.h5" in capsys.readouterr().err


def test_preprocess_pair(
    tmp_path: Path, protein: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ligand = tmp_path / "synthetic.sdf"
    ligand.write_text(
        "synthetic\n  TPM\n\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.4000    0.4000    0.4000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.7000    0.4000    0.4000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  2  0\nM  END\n$$$$\n"
    )
    monkeypatch.setattr(preprocess, "PATH2DATA", str(tmp_path))
    assert preprocess.process_pair((protein, ligand))
    with (tmp_path / f"{tmp_path.name}.pickle").open("rb") as stream:
        samples = pickle.load(stream)
    assert samples["ligand_types"] == [8, 52, 32, 52]
    assert np.shape(samples["distances"]) == (4, 4, 3)


def test_grid_size_independent_of_center(tmp_path: Path) -> None:
    (tmp_path / "weights_Car.h5").touch()
    predictor = PDBPredictor(tmp_path, resolution=0.5)
    predictor.range_ = np.full(3, 2.0)
    for center in (np.zeros(3), np.array([5.06, 6.46, 16.86])):
        predictor.center = center
        predictor.generate_grid()
        assert predictor.shape == (8, 8, 8)
        np.testing.assert_allclose(predictor.grid[0], center - 2)
        np.testing.assert_allclose(predictor.grid[-1], center + 1.5)
