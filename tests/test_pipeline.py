"""Whole runs on two small images with known spots (stand-in models, see pipeline_run.py)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from src.util import forget_skipped_channels, is_model_load_error, mark_skipped

ROOT = Path(__file__).parent.parent
RUNNER = Path(__file__).parent / "pipeline_run.py"


class Experiment:
    """Input folder, config and results of one koopa-luigi analysis."""

    def __init__(self, path: Path):
        self.path = path
        self.output = path / "out"
        (path / "in").mkdir()
        self.output.mkdir()

    def image(
        self, name: str, spots: tuple[int, ...], first: tuple[int, ...] = (0, 0, 0), size: int = 256
    ) -> None:
        """One channel per count, five planes, one cell; so many spots, seen in all planes.

        The spots sit on the same places in all channels, counted from place `first`.
        """
        image = np.full((len(spots), 5, size, size), 100, dtype=np.uint16)
        image[:, :, 60:200, 60:200] = 5_000
        for channel, count in enumerate(spots):
            for n in range(first[channel], first[channel] + count):
                image[channel, :, 80 + 20 * n, 100] = 65_000
        tifffile.imwrite(self.path / "in" / f"{name}.tif", image)

    def config(self, models: tuple[str, ...], **options: object) -> None:
        """Write koopa.cfg; models are the contents of the model files, one per channel."""
        for channel, content in enumerate(models):
            (self.path / f"model{channel}.h5").write_text(content)
        options = {
            "input_path": self.path / "in",
            "output_path": self.output,
            "file_ext": "tif",
            "detect_channels": list(range(len(models))),
            "detect_models": [str(self.path / f"model{c}.h5") for c in range(len(models))],
            "selection": "nuclei",
            "min_size_nuclei": 100,
            "min_size_cyto": 100,
            "gap_frames": 0,
            **options,
        }
        lines = []
        for line in (ROOT / "koopa.cfg").read_text().splitlines():
            key = line.split(" = ")[0]
            lines.append(f"{key} = {options[key]}" if key in options else line)
        (self.path / "koopa.cfg").write_text("\n".join(lines))

    def run(
        self, *args: str, environment: str = "legacy", **variables: str
    ) -> subprocess.CompletedProcess:
        """Start koopa-luigi like a person does, in a new process."""
        return subprocess.run(
            [sys.executable, RUNNER, "--config", self.path / "koopa.cfg", "--workers", "1", *args],
            cwd=ROOT,
            env={
                **os.environ, "PYTHONPATH": str(ROOT), "KOOPA_TEST_ENV": environment, **variables
            },
            capture_output=True,
            text=True,
        )

    def script(self, name: str) -> subprocess.CompletedProcess:
        """Run cpu.sh or gpu.sh with both environments replaced by the stand-in runner."""
        folder = self.path / "scripts"
        folder.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, folder)
        for env in ("legacy", "modern"):
            script = folder / f"run_{env}.sh"
            script.write_text(
                f"#!/bin/bash\necho {env} >> {folder}/started\n"
                f"KOOPA_TEST_ENV={env} exec {sys.executable} {RUNNER} \"$@\"\n"
            )
            script.chmod(0o755)
        return subprocess.run(
            ["bash", folder / name, self.path / "koopa.cfg"],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
        )

    @property
    def started(self) -> list[str]:
        return (self.path / "scripts" / "started").read_text().split()

    def spots(self) -> dict[tuple[str, int], int]:
        """Rows of summary.csv per file and channel."""
        summary = pd.read_csv(self.output / "summary.csv")
        return summary.groupby(["FileID", "channel"]).size().to_dict()


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    return Experiment(tmp_path)


def test_file_without_spots_stays_failed(experiment):
    """cpu.sh, and a second start by hand, must not turn the failure into a success."""
    experiment.image("empty", spots=(0, 0))
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))

    result = experiment.script("cpu.sh")
    assert experiment.started == ["legacy"]
    assert result.returncode == 1

    again = experiment.run()
    assert again.returncode == 1
    assert "FAILED FILES" in again.stdout
    assert "files processed successfully" not in again.stdout
    assert experiment.spots() == {("good", 0): 3, ("good", 1): 2}


def test_failed_file_can_succeed_later(experiment):
    """The remembered failure goes away when the file is analysed again."""
    experiment.image("a", spots=(0, 0))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 1
    experiment.image("a", spots=(1, 1))
    shutil.rmtree(experiment.output)
    experiment.output.mkdir()
    assert experiment.run().returncode == 0

    experiment.image("b", spots=(0, 0))
    (experiment.output / "summary.csv").unlink()
    assert experiment.run().returncode == 1
    experiment.image("b", spots=(2, 2))
    for path in experiment.output.rglob("b.*"):
        path.unlink()
    (experiment.output / "summary.csv").unlink()
    assert experiment.run().returncode == 0
    assert experiment.spots()["b", 0] == 2


@pytest.mark.parametrize("script", ["cpu.sh", "gpu.sh"])
def test_second_environment_starts_for_a_model_that_does_not_load(experiment, script):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("modern", "modern"))
    result = experiment.script(script)
    assert experiment.started == ["legacy", "modern"]
    assert result.returncode == 0, result.stdout


def test_second_environment_starts_if_the_first_is_not_installed(tmp_path):
    for name in ("cpu.sh", "run_legacy.sh"):
        shutil.copy(ROOT / name, tmp_path)
    modern = tmp_path / "run_modern.sh"
    modern.write_text("#!/bin/bash\nexit 0\n")
    modern.chmod(0o755)
    assert subprocess.run(["bash", tmp_path / "cpu.sh"], capture_output=True).returncode == 0


def test_alignment_model_starts_the_second_environment(experiment):
    """The alignment loads a model as well, and its error may not mention Keras."""
    experiment.image("good", spots=(3, 2))
    beads = experiment.path / "beads"
    beads.mkdir()
    for channel in (0, 1):
        tifffile.imwrite(beads / f"beads_{channel}.tif", np.zeros((64, 64), dtype=np.uint16))
    model = experiment.path / "alignment.h5"
    model.write_text("modern, reworded")
    experiment.config(
        models=("any", "any"), alignment_enabled=True, alignment_path=beads, alignment_model=model
    )
    experiment.script("cpu.sh")
    assert experiment.started == ["legacy", "modern"]


def test_error_text_about_keras_is_no_model_error():
    """A folder called keras must not start the second environment for a broken image."""

    def load_model():
        raise ValueError("Model could not be imported.")

    try:
        load_model()
    except ValueError as error:
        assert is_model_load_error(error)
    assert not is_model_load_error(ValueError("Could not merge channels: /keras/Functional_01.nd"))


def test_gpu_stage_ignores_failures_that_only_the_cpu_stage_can_repair(experiment):
    """`sbatch -d afterok` waits for exit code 0 of the GPU stage; the CPU stage still fails."""
    experiment.image("empty", spots=(0, 0))
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))
    assert [
        experiment.run(*args).returncode for args in (["--gpu"], [], ["--gpu"], [])
    ] == [0, 1, 0, 1]


def test_only_skipped_detections_are_deleted(tmp_path):
    """Channel 1 of image a was skipped; image b and channels 0 and 10 keep their results."""
    kept = [
        "detection_raw_c1/b", "detection_raw_c10/a", "detection_final_c10/a",
        "colocalization_0-10/a", "colocalization_0-1/b", "detection_raw_c0/a",
    ]
    deleted = ["detection_raw_c1/a", "detection_final_c1/a", "colocalization_0-1/a"]
    for name in kept + deleted:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / f"{name}.parq").touch()
    (tmp_path / "summary.csv").touch()
    mark_skipped(str(tmp_path / "detection_raw_c1" / "a.parq"))
    forget_skipped_channels(str(tmp_path))
    left = {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if path.is_file()}
    assert left == {f"{name}.parq" for name in kept}


def test_first_run_with_nuclei_and_cyto_finishes(experiment):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"), selection="both", remove_border=False)
    result = experiment.run()
    assert result.returncode == 0, result.stdout
    assert experiment.spots() == {("good", 0): 3, ("good", 1): 2}


MODES = {"projection": {}, "3d": {"do_3d": True}, "timeseries": {"do_timeseries": True}}
COLOC = {"coloc_enabled": True, "coloc_channels": "[(0, 1)]"}


@pytest.mark.parametrize("mode", MODES)
def test_skipped_channel_is_named_and_detected_later(experiment, mode):
    """--skip-incompatible gives no spots for that channel now, and all of them later."""
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "modern"), **MODES[mode])

    first = experiment.run("--skip-incompatible")
    assert first.returncode == 0, first.stdout
    assert "Channel 1 was SKIPPED" in first.stdout

    second = experiment.run(environment="modern")
    assert second.returncode == 0, second.stdout
    assert "SKIPPED" not in second.stdout
    planes = 5 if mode == "timeseries" else 1
    assert experiment.spots() == {("good", 0): 3 * planes, ("good", 1): 2 * planes}


@pytest.mark.parametrize("mode", MODES)
def test_colocalization_without_a_skipped_channel(experiment, mode):
    """Image b lacks its partner channel: its pair is named and left empty, image a stays whole."""
    experiment.image("a", spots=(3, 2))
    experiment.config(models=("any", "modern"), **MODES[mode], **COLOC)
    assert experiment.run(environment="modern").returncode == 0
    experiment.image("b", spots=(3, 2))
    (experiment.output / "summary.csv").unlink()

    skipped = experiment.run("--skip-incompatible")
    assert skipped.returncode == 0, skipped.stdout
    assert "Colocalization 0-1 is MISSING in 1 file(s): b" in skipped.stdout
    planes = 5 if mode == "timeseries" else 1
    whole = {("a", 0): 3 * planes, ("a", 1): 2 * planes}
    assert experiment.spots() == {**whole, ("b", 0): 3 * planes}
    summary = pd.read_csv(experiment.output / "summary.csv").set_index("FileID")
    assert (summary.loc["a", "coloc_particle_0-1"] > 0).sum() == 4 * planes  # two pairs
    assert summary.loc["b", "coloc_particle_0-1"].isna().all()  # unknown, not "no partner"

    later = experiment.run(environment="modern")
    assert later.returncode == 0, later.stdout
    assert "MISSING" not in later.stdout
    assert experiment.spots() == {**whole, ("b", 0): 3 * planes, ("b", 1): 2 * planes}


@pytest.mark.parametrize("mode", ["projection", "timeseries"])
def test_colocalization_finds_the_known_pairs(experiment, mode):
    """Spots count from 1 in each channel; the partner column holds that number, or 0."""
    experiment.image("good", spots=(3, 2), first=(0, 1))
    experiment.config(models=("any", "any"), **MODES[mode], **COLOC)
    result = experiment.run()
    assert result.returncode == 0, result.stdout
    summary = pd.read_csv(experiment.output / "summary.csv")
    columns = ["channel", "y", "particle_0-1", "coloc_particle_0-1"]
    assert set(summary[columns].itertuples(index=False, name=None)) == {
        (0, 80, 1, 0), (0, 100, 2, 1), (0, 120, 3, 2), (1, 100, 1, 2), (1, 120, 2, 3),
    }


@pytest.mark.parametrize("mode", MODES)
def test_channel_without_spots_has_no_partners(experiment, mode):
    """A model that ran and found nothing is a result: nothing colocalizes."""
    experiment.image("good", spots=(3, 0))
    experiment.config(models=("any", "any"), **MODES[mode], **COLOC)
    result = experiment.run()
    assert result.returncode == 0, result.stdout
    assert "MISSING" not in result.stdout
    summary = pd.read_csv(experiment.output / "summary.csv")
    assert (summary["coloc_particle_0-1"] == 0).all()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("skip", [False, True])
def test_each_detection_is_one_row_with_overlapping_pairs(experiment, mode, skip):
    """Channel 0 is in both pairs: its spots carry both partners in one row."""
    experiment.image("good", spots=(3, 1, 2), first=(0, 0, 1))
    experiment.config(
        models=("any", "any", "modern"),
        **MODES[mode],
        coloc_enabled=True,
        coloc_channels="[(0, 1), (0, 2)]",
    )
    result = (
        experiment.run("--skip-incompatible") if skip else experiment.run(environment="modern")
    )
    assert result.returncode == 0, result.stdout
    planes = 5 if mode == "timeseries" else 1
    detected = {("good", 0): 3 * planes, ("good", 1): planes, ("good", 2): 2 * planes}
    if skip:
        del detected["good", 2]
    assert experiment.spots() == detected

    summary = pd.read_csv(experiment.output / "summary.csv")
    reference = summary[summary["channel"] == 0].drop_duplicates("y").sort_values("y")
    if mode == "3d":  # tracks are numbered by brightness there, and all are equally bright
        reference = reference.assign(**{"coloc_particle_0-2": reference["coloc_particle_0-2"] > 0})
        assert skip or list(reference["coloc_particle_0-2"]) == [False, True, True]
        return
    assert list(reference["particle_0-2"]) == [1, 2, 3]
    assert list(reference["coloc_particle_0-1"]) == [1, 0, 0]
    partners = reference["coloc_particle_0-2"]
    assert partners.isna().all() if skip else list(partners) == [0, 1, 2]


@pytest.mark.parametrize(("min_frames", "pairs"), [(5, 1), (6, 0)])
def test_tracks_are_partners_from_min_frames_on(experiment, min_frames, pairs):
    """The two tracks are together in all five frames."""
    experiment.image("good", spots=(1, 1))
    experiment.config(models=("any", "any"), do_timeseries=True, min_frames=min_frames, **COLOC)
    result = experiment.run()
    assert result.returncode == 0, result.stdout
    summary = pd.read_csv(experiment.output / "summary.csv")
    assert set(summary["coloc_particle_0-1"]) == {pairs}


@pytest.mark.parametrize("mode", MODES)
def test_skipped_partner_leaves_the_same_columns(experiment, mode):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "modern"), **MODES[mode], **COLOC)
    assert experiment.run("--skip-incompatible").returncode == 0
    summary = pd.read_csv(experiment.output / "summary.csv")
    assert set(summary["particle_0-1"]) == {1, 2, 3}


def test_changed_setting_needs_a_new_output_folder(experiment):
    """Old results stay as they are, also if the changed config is the one in that folder."""
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"), do_timeseries=True)
    assert experiment.run().returncode == 0
    results = (experiment.output / "summary.csv").read_text()

    experiment.config(models=("any", "any"), do_timeseries=True, frame_start=2)
    for config in (experiment.path / "koopa.cfg", experiment.output / "koopa.cfg"):
        if config.parent == experiment.output:
            shutil.copy(experiment.path / "koopa.cfg", config)
        changed = experiment.run("--config", config)
        assert changed.returncode == 1
        assert "frame_start: 0 -> 2" in changed.stderr
        assert "new output folder" in changed.stderr
    assert (experiment.output / "summary.csv").read_text() == results


def test_moved_files_are_no_changed_setting(experiment):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 0
    moved = experiment.path / "moved"
    moved.mkdir()
    for path in ("in", "out", "model0.h5", "model1.h5"):
        shutil.move(experiment.path / path, moved / path)
    config = experiment.path / "koopa.cfg"
    config.write_text(config.read_text().replace(f"{experiment.path}/", f"{moved}/"))
    result = experiment.run("--workers", "2")
    assert result.returncode == 0, result.stdout + result.stderr


def test_saved_config_continues_its_own_results(experiment):
    """The koopa.cfg in the output folder also holds a version and a time; they are no setting."""
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 0
    copy = shutil.copy(experiment.output / "koopa.cfg", experiment.path / "copy.cfg")
    assert experiment.run().returncode == 0
    again = experiment.run("--config", copy)
    assert again.returncode == 0, again.stderr


@pytest.mark.parametrize("left", ["preprocessed", "summary.csv"])
def test_results_of_unknown_settings_need_a_new_output_folder(experiment, left):
    """Version 0.1.1 saved only koopa.cfg, and people edit that file."""
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 0
    for path in experiment.output.iterdir():
        if path.name not in (left, "koopa.cfg"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    result = experiment.run()
    assert result.returncode == 1
    assert "new output folder" in result.stderr


def test_other_image_or_model_of_the_same_name_needs_a_new_output_folder(experiment):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 0

    experiment.config(models=("any", "any, retrained"))
    model = experiment.run()
    assert model.returncode == 1
    assert "detect_models" in model.stderr

    experiment.config(models=("any", "any"))
    experiment.image("good", spots=(1, 1), size=300)
    image = experiment.run()
    assert image.returncode == 1
    assert "image good" in image.stderr
    assert experiment.spots() == {("good", 0): 3, ("good", 1): 2}


@pytest.mark.parametrize("change", ["removed", "added"])
def test_finished_summary_belongs_to_its_list_of_images(experiment, change):
    for name in ("a", "b"):
        experiment.image(name, spots=(3, 2))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 0
    if change == "removed":
        (experiment.path / "in" / "b.tif").unlink()
    else:
        experiment.image("c", spots=(3, 2))
    result = experiment.run()
    assert result.returncode == 1
    assert f"image {'b' if change == 'removed' else 'c'}: {change}" in result.stderr
    assert "new output folder" in result.stderr


def test_broken_image_can_be_taken_out(experiment):
    """Without a summary nothing holds the spots of that image."""
    experiment.image("good", spots=(3, 2))
    broken = experiment.path / "in" / "broken.tif"
    broken.write_bytes(b"no image")
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 1
    broken.unlink()
    result = experiment.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert experiment.spots() == {("good", 0): 3, ("good", 1): 2}


def test_other_cellpose_weights_need_a_new_output_folder(experiment):
    """The config names no model then: Cellpose takes its own file, or downloads it."""
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"), method_nuclei="cellpose")
    caches = [experiment.path / "cache", experiment.path / "other_cache"]
    for cache in caches:
        cache.mkdir()
    (caches[1] / "cpsam").write_text("other weights")
    results = [
        experiment.run(KOOPA_TEST_CELLPOSE="1", CELLPOSE_MODELS_PATH=str(cache))
        for cache in (caches[0], caches[0], caches[1])
    ]
    assert [result.returncode for result in results] == [0, 0, 1], results[0].stdout
    assert "cpsam" in results[2].stderr


def test_summary_without_spots_keeps_its_headers(experiment):
    experiment.image("empty", spots=(0, 0))
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 1
    for name in ("summary.csv", "summary_cells.csv"):
        summary = pd.read_csv(experiment.output / name)
        assert len(summary) == 0
        assert {"FileID", "cell_id"} <= set(summary)


def test_broken_image_can_be_exported_again(experiment):
    """It has no results yet, so the finished images stay and the run goes on."""
    experiment.image("again.1", spots=(3, 2))
    broken = experiment.path / "in" / "again.tif"
    broken.write_bytes(b"no image")
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 1
    experiment.image("again", spots=(1, 1))
    result = experiment.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert experiment.spots()["again", 0] == 1


def test_setting_can_be_corrected_before_there_are_results(experiment):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"), file_ext="nd2")
    assert experiment.run().returncode == 1
    experiment.config(models=("any", "any"))
    assert experiment.run().returncode == 0


def test_broken_image_goes_before_a_model_that_does_not_load(experiment):
    """The second environment cannot repair the image, so it does not start."""
    experiment.image("good", spots=(3, 2))
    (experiment.path / "in" / "broken.tif").write_bytes(b"no image")
    experiment.config(models=("modern", "modern"))
    result = experiment.script("cpu.sh")
    assert experiment.started == ["legacy"]
    assert result.returncode == 1


def test_crashed_worker_goes_before_a_model_that_does_not_load(experiment):
    """A killed process cannot report its failure; it is still no model error."""
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("modern", "crash"))
    assert experiment.run("--workers", "2").returncode == 1


@pytest.mark.parametrize("environment", ["legacy", "modern"])
def test_missing_parquet_engine_is_no_model_error(experiment, environment):
    experiment.image("good", spots=(3, 2))
    experiment.config(models=("any", "any"))
    result = experiment.run(environment=environment, KOOPA_TEST_NO_PARQUET="1")
    assert result.returncode == 1
    assert "pyarrow" in result.stdout + (experiment.output / "koopa.log").read_text()


def test_folder_with_the_name_of_a_model_library_is_no_model_error():
    """Somebody may keep koopa-luigi in a folder called torch."""
    code = compile("raise ImportError('Unable to find a usable engine')", "/torch/spots.py", "exec")
    with pytest.raises(ImportError) as raised:
        exec(code, {"__name__": "src.spots"})
    assert not is_model_load_error(raised.value)


def test_only_a_missing_model_library_is_a_model_error():
    assert is_model_load_error(ImportError("No module", name="cellpose.models"))
    assert not is_model_load_error(ImportError("Unable to find a parquet engine"))
    assert not is_model_load_error(ImportError("No module", name="nd2reader"))
