from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import sys
import platform
import time
import traceback
import warnings
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Suppress noisy warnings before importing libraries
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*UnconsumedParameterWarning.*")
warnings.filterwarnings("ignore", message=".*Compiled the loaded model.*")

# Suppress TensorFlow/Keras logging before import
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # FATAL only
os.environ["CELLPOSE_QUIET"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Suppress stdout/stderr during koopa import (hides cellpose banner)
# Use BOTH Python-level and file descriptor level redirection
import io as _io

sys.stdout.flush()
sys.stderr.flush()
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
_saved_stdout_fd = os.dup(1)
_saved_stderr_fd = os.dup(2)
_saved_stdout = sys.stdout
_saved_stderr = sys.stderr
try:
    os.dup2(_devnull_fd, 1)
    os.dup2(_devnull_fd, 2)
    sys.stdout = _io.StringIO()
    sys.stderr = _io.StringIO()
    import koopa.config
    import koopa.io
finally:
    sys.stdout = _saved_stdout
    sys.stderr = _saved_stderr
    os.dup2(_saved_stdout_fd, 1)
    os.dup2(_saved_stderr_fd, 2)
    os.close(_devnull_fd)
    os.close(_saved_stdout_fd)
    os.close(_saved_stderr_fd)

import luigi

# Suppress Luigi's UnconsumedParameterWarning
from luigi.task import UnconsumedParameterWarning

warnings.filterwarnings("ignore", category=UnconsumedParameterWarning)

# Consistent logger name for the entire package
LOGGER_NAME = "koopa"


# Exit code of koopa-luigi when a model does not load in this environment.
# cpu.sh and gpu.sh try the second environment only for this code.
EXIT_MODEL_NOT_LOADED = 3


# A missing or broken one of these may work in the other environment.
MODEL_LIBRARIES = {"cellpose", "deepblink", "keras", "segmentation_models", "tensorflow", "torch"}


class ModelLoadError(RuntimeError):
    """A detection model does not load in the current environment."""


def is_version_mismatch(message: str) -> bool:
    """Check if an error message is typical for a model of another Keras version."""
    keywords = ("trainable", "SpatialDropout2D", "Functional", "keras")
    return any(keyword in message for keyword in keywords)


def is_model_load_error(error: BaseException) -> bool:
    """Check if another environment may help: a model or its library did not load.

    Messages differ between Keras versions and deepblink hides them, so the
    place where the error comes from decides.
    """
    if isinstance(error, ModelLoadError):
        return True
    frames = [frame for frame, _ in traceback.walk_tb(error.__traceback__)]
    if isinstance(error, ImportError):
        modules = [error.name or "", *(frame.f_globals.get("__name__", "") for frame in frames)]
        return not MODEL_LIBRARIES.isdisjoint(module.split(".")[0] for module in modules)
    return any(frame.f_code.co_name == "load_model" for frame in frames)


def mark_skipped(detection_path: str) -> None:
    """Note that a detection file (still to be written) stands for a skipped channel.

    Marked before the file exists, so an aborted run leaves no unmarked empty result.
    """
    os.makedirs(os.path.dirname(detection_path), exist_ok=True)
    with open(f"{detection_path}.skipped", "w"):
        pass


def is_skipped(output_path: str, channel: int, file_id: str) -> bool:
    """Check if the detection of this channel was skipped with --skip-incompatible."""
    return os.path.exists(
        os.path.join(output_path, f"detection_raw_c{channel}", f"{file_id}.parq.skipped")
    )


def _skipped_detections(output_path: str) -> list[tuple[str, str]]:
    """Channel and FileID of all detections skipped with --skip-incompatible."""
    root = Path(output_path)
    found = []
    for marker in sorted(root.glob("detection_raw_c*/**/*.parq.skipped")):
        folder = marker.relative_to(root).parts[0]
        file_id = str(marker.relative_to(root / folder))[: -len(".parq.skipped")]
        found.append((folder[len("detection_raw_c"):], file_id))
    return found


def skipped_channels(output_path: str) -> dict[str, int]:
    """Number of files per channel that were skipped with --skip-incompatible."""
    return dict(Counter(channel for channel, _ in _skipped_detections(output_path)))


def missing_colocalizations(
    output_path: str, pairs: list[tuple[int, int]]
) -> dict[str, list[str]]:
    """FileIDs per channel pair that have no colocalization, because a channel was skipped."""
    skipped = _skipped_detections(output_path)
    missing = {
        f"{reference}-{transform}": sorted(
            {file_id for channel, file_id in skipped if channel in (str(reference), str(transform))}
        )
        for reference, transform in pairs
    }
    return {pair: files for pair, files in missing.items() if files}


def forget_skipped_channels(output_path: str) -> None:
    """Delete skipped detections and all that was made from them, so that they run again."""
    root = Path(output_path)
    skipped = _skipped_detections(output_path)
    # The markers go last: after an abort the next run finishes the job
    if skipped:
        for name in ("summary.csv", "summary_cells.csv", ".gpu_complete"):
            (root / name).unlink(missing_ok=True)
    for channel, file_id in skipped:
        folders = [f"detection_raw_c{channel}", f"detection_final_c{channel}"]
        folders += [
            folder.name for folder in root.glob("colocalization_*")
            if channel in folder.name[len("colocalization_"):].split("-")
        ]
        for folder in folders:
            (root / folder / f"{file_id}.parq").unlink(missing_ok=True)
        (root / folders[0] / f"{file_id}.parq.skipped").unlink()


class FileStatusTracker:
    """Track file processing status across the pipeline using file-based persistence.

    Uses a JSON file to persist status across worker processes.

    Statuses:
    - pending: File discovered but not yet processed
    - processing: Currently being processed
    - success: Completed successfully
    - failed: Failed with error
    - skipped: Already completed (output exists)
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._status_file = None
            cls._instance._registered_files = set()
            cls._instance._pre_existing_files = set()
        return cls._instance

    def set_output_path(self, output_path: str, gpu: bool = False):
        """Set the output path for the status file and start it for a new run.

        A finished summary is not built again, so files that are missing in it stay
        failed until a run processes them. The GPU stage builds no summary: it
        only passes these failures on ("earlier") to the CPU stage.
        """
        self._status_file = os.path.join(output_path, ".file_status.json")
        old = self._read_status()
        errors = old.get("errors", {})
        failed = old.get("earlier", {}) | {
            name: errors.get(name)
            for name, status in old["files"].items() if status == "failed"
        }
        if gpu:
            self._write_status({"files": {}, "errors": {}, "earlier": failed})
        else:
            self._write_status({"files": dict.fromkeys(failed, "failed"), "errors": failed})

    def _read_status(self) -> dict:
        """Read status from file."""
        if not self._status_file or not os.path.exists(self._status_file):
            return {"files": {}, "errors": {}}
        try:
            with open(self._status_file, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"files": {}, "errors": {}}

    def _write_status(self, data: dict):
        """Write status to file with locking."""
        import fcntl
        if not self._status_file:
            return
        try:
            with open(self._status_file, "w") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                json.dump(data, f, indent=2)
                f.flush()
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except IOError:
            pass

    def _get_status_file(self) -> str:
        """Get the status file path, deriving from config if needed (for worker processes)."""
        if self._status_file:
            return self._status_file
        # Worker process - derive from config
        try:
            config = get_configuration()
            return os.path.join(config["output_path"], ".file_status.json")
        except (RuntimeError, KeyError):
            return None

    def _update_status(
        self, file_id: str, status: str, error: str = None, cause: str = None
    ):
        """Update status for a single file (thread-safe with file locking)."""
        import fcntl
        status_file = self._get_status_file()
        if not status_file:
            return
        try:
            # Open for read+write
            with open(status_file, "r+") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = {"files": {}, "errors": {}}
                if cause:
                    data.setdefault("causes", []).append(cause)
                else:
                    data["files"][file_id] = status
                if error:
                    data["errors"][file_id] = error
                f.seek(0)
                f.truncate()
                json.dump(data, f, indent=2)
                f.flush()  # before others may read
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except (IOError, FileNotFoundError):
            pass

    def reset(self):
        """Reset tracker for new pipeline run."""
        self._registered_files = set()
        self._pre_existing_files = set()
        if self._status_file and os.path.exists(self._status_file):
            os.remove(self._status_file)

    def register_file(self, file_id: str, already_complete: bool = False):
        """Register a file for tracking."""
        self._registered_files.add(file_id)
        if already_complete:
            self._pre_existing_files.add(file_id)

    def mark_processing(self, file_id: str):
        """Mark file as currently processing."""
        self._update_status(file_id, "processing")

    def mark_success(self, file_id: str):
        """Mark file as successfully completed."""
        self._update_status(file_id, "success")

    def mark_failed(self, file_id: str, error: str = None):
        """Mark file as failed with optional error message."""
        self._update_status(file_id, "failed", error)

    def mark_task_failure(self, is_model_error: bool):
        """Note why a task failed: a model that does not load here, or anything else."""
        self._update_status("", "", cause="model" if is_model_error else "other")

    def only_models_failed(self, failed_tasks: int) -> bool:
        """Check if another environment may finish this run: a model stopped each failed task.

        A task whose process died reports no cause, so it counts as another reason.
        """
        causes = self._read_status().get("causes", [])
        return failed_tasks > 0 and causes == ["model"] * failed_tasks

    def get_status(self, file_id: str) -> str:
        """Get status of a file."""
        data = self._read_status()
        return data["files"].get(file_id, "unknown")

    def get_error(self, file_id: str) -> str:
        """Get error message for a file."""
        data = self._read_status()
        return data["errors"].get(file_id)

    def get_summary(self) -> tuple[dict[str, list[str]], dict[str, str]]:
        """Get summary of all file statuses."""
        data = self._read_status()
        summary = {
            "success": [],
            "failed": [],
            "skipped": [],
            "pending": [],
            "processing": [],
        }

        # Get status from file for all registered files
        for file_id in self._registered_files:
            status = data["files"].get(file_id)
            if status in summary:
                summary[status].append(file_id)
            elif file_id in self._pre_existing_files:
                # File was pre-existing and not processed this run
                summary["skipped"].append(file_id)
            else:
                # File was registered but no status recorded - likely failed before tracking
                summary["pending"].append(file_id)

        return summary, data.get("errors", {})

    def has_failures(self) -> bool:
        """Check if any files failed."""
        data = self._read_status()
        return any(status == "failed" for status in data["files"].values())

    def _simplify_error(self, error: str) -> str:
        """Simplify error messages for non-technical users."""
        if not error:
            return "Unknown error"

        # Extract just the key message, remove full paths
        error = error.replace("Failed to load image: ", "")

        # Common error patterns -> simple explanations
        if "Could not merge channels" in error or "all input arrays must have the same shape" in error:
            return "Image channels have mismatched sizes (corrupted or incomplete file)"
        if "not found" in error.lower():
            return "File not found"
        if "permission" in error.lower():
            return "Permission denied"
        if "memory" in error.lower():
            return "Out of memory"
        if "dimension" in error.lower() or "shape" in error.lower():
            return "Invalid image dimensions"

        # Truncate long errors
        if len(error) > 80:
            return error[:77] + "..."
        return error

    def format_summary(self, pipeline_complete: bool = True) -> list[str]:
        """Format summary for display. Returns list of log lines."""
        summary, errors = self.get_summary()
        lines = []

        total = len(self._registered_files)
        success_count = len(summary["success"])
        failed_count = len(summary["failed"])
        skipped_count = len(summary["skipped"])
        pending_count = len(summary["pending"]) + len(summary["processing"])

        lines.append("")
        lines.append("=" * 50)
        lines.append("  RESULTS")
        lines.append("=" * 50)

        # Show a simple status line
        if pipeline_complete and total > 0 and failed_count == 0 and pending_count == 0:
            lines.append(f"  All {total} files processed successfully!")
        else:
            lines.append(f"  {success_count + skipped_count} of {total} files OK")
            if failed_count > 0:
                lines.append(f"  {failed_count} file(s) FAILED")
            if pending_count > 0:
                lines.append(f"  {pending_count} file(s) INCOMPLETE")
            if not pipeline_complete:
                lines.append("  Pipeline did not complete.")

        lines.append("")
        lines.append(f"  New:      {success_count} processed this run")
        lines.append(f"  Skipped:  {skipped_count} already done")
        if failed_count > 0:
            lines.append(f"  Failed:   {failed_count}")
        lines.append("")

        # Only list failed files (not success/skipped - too verbose)
        if summary["failed"]:
            lines.append("-" * 50)
            lines.append("  FAILED FILES")
            lines.append("-" * 50)
            for f in sorted(summary["failed"]):
                lines.append(f"  {f}")
                error = self._simplify_error(errors.get(f))
                lines.append(f"    -> {error}")
            lines.append("")

        lines.append("=" * 50)
        return lines


# Global tracker instance
file_tracker = FileStatusTracker()


def get_logger(name: str = None) -> logging.Logger:
    """Get a logger with consistent naming.

    Args:
        name: Optional suffix for the logger (e.g., 'detect', 'segment')
              If None, returns the root koopa logger.

    Returns:
        Logger instance with name 'koopa' or 'koopa.{name}'
    """
    if name:
        return logging.getLogger(f"{LOGGER_NAME}.{name}")
    return logging.getLogger(LOGGER_NAME)


def set_logging(output_path: str | None = None, verbose: bool = False, append: bool = False) -> None:
    """Configure logging with console and file output.

    Args:
        output_path: Directory to write koopa.log file. If None, file logging disabled.
        verbose: If True, use DEBUG level. If False (default), use INFO level.
        append: If True, append to existing log file (for worker processes).

    Console shows only koopa logs at INFO (or DEBUG if verbose).
    File captures ALL logs from ALL loggers at DEBUG level.
    """
    # Determine console log level
    console_level = logging.DEBUG if verbose else logging.INFO

    # === ROOT LOGGER: captures everything to file ===
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Capture everything
    root_logger.handlers.clear()

    # File handler on root logger - captures ALL logs from ALL loggers
    if output_path:
        log_file = os.path.join(output_path, "koopa.log")
        file_mode = "a" if append else "w"
        file_handler = logging.FileHandler(log_file, mode=file_mode)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(asctime)s │ %(levelname)-8s │ %(name)-25s │ %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_format)
        root_logger.addHandler(file_handler)

    # === KOOPA LOGGER: console output for user ===
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = True  # Let logs go to root's file handler too

    # Console handler - only for koopa logger, clean output for terminal
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_format = logging.Formatter(
        "%(asctime)s │ %(levelname)-5s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # === THIRD-PARTY LOGGERS: suppress console, but allow file logging ===
    # These loggers will propagate to root (file) but not print to console
    noisy_loggers = [
        "luigi",
        "luigi-interface",
        "luigi.scheduler",
        "luigi.worker",
        "luigi.task",
        "tensorflow",
        "tf2onnx",
        "absl",
        "cellpose",
        "cellpose.core",
        "cellpose.models",
        "cellpose.io",
        "numba",
        "h5py",
        "PIL",
        "matplotlib",
        "urllib3",
        "keras",
    ]
    for logger_name in noisy_loggers:
        noisy = logging.getLogger(logger_name)
        noisy.handlers.clear()  # Remove any console handlers
        noisy.propagate = True  # Allow propagation to root for file logging
        # Set WARNING level to prevent DEBUG spam (numba alone produces millions of DEBUG lines)
        noisy.setLevel(logging.WARNING)


@contextmanager
def suppress_stdout() -> Generator[None, None, None]:
    """Temporarily suppress stdout/stderr (for silencing noisy library imports).

    Uses BOTH Python-level (sys.stdout) and file descriptor level redirection
    to catch all output including C-level prints and cellpose banner.
    """
    import io

    # Flush before redirecting
    sys.stdout.flush()
    sys.stderr.flush()

    # Save originals
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    saved_stdout = sys.stdout
    saved_stderr = sys.stderr

    try:
        # Redirect at both levels
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        yield
    finally:
        # Restore at both levels
        sys.stdout = saved_stdout
        sys.stderr = saved_stderr
        os.dup2(saved_stdout_fd, 1)
        os.dup2(saved_stderr_fd, 2)
        os.close(devnull_fd)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)


@contextmanager
def log_timing(logger: logging.Logger, operation: str, file_id: str | None = None) -> Generator[None, None, None]:
    """Context manager to log operation timing.

    Args:
        logger: Logger instance to use
        operation: Description of the operation being timed
        file_id: Optional file identifier for context

    Usage:
        with log_timing(self.logger, "spot detection", "file_001"):
            # do work
    """
    context = f"[{file_id}] " if file_id else ""
    logger.debug(f"{context}Starting {operation}")
    start_time = time.perf_counter()
    exc_occurred = False
    try:
        yield
    except BaseException:
        exc_occurred = True
        raise
    finally:
        elapsed = time.perf_counter() - start_time
        if elapsed < 60:
            time_str = f"{elapsed:.1f}s"
        else:
            minutes = int(elapsed // 60)
            seconds = elapsed % 60
            time_str = f"{minutes}m {seconds:.1f}s"
        if exc_occurred:
            logger.error(f"{context}{operation.capitalize()} failed after {time_str}")
        else:
            logger.info(f"{context}{operation.capitalize()} completed in {time_str}")


def _load_configuration(path: str | os.PathLike):
    """Load and validate config, accepting known removed options."""
    cfg = koopa.io.load_config(path)
    # Older koopa releases still support this option; preserve it there.
    if (
        "cellpose_resample" not in koopa.config.CONFIGS["SegmentationCells"]
        and cfg.has_option("SegmentationCells", "cellpose_resample")
    ):
        if cfg.remove_option("SegmentationCells", "cellpose_resample"):
            warnings.warn(
                "SegmentationCells>cellpose_resample is deprecated and ignored; "
                "Cellpose resampling is always enabled. Remove it from your config.",
                UserWarning,
                stacklevel=2,
            )
    koopa.config.validate_config(cfg)
    return cfg


# Describes what the results in an output folder were made from.
RESULTS_RECORD = ".koopa_results.json"

# Whatever a run leaves behind for later runs to use again. The folders hold one file per image.
RESULT_FOLDERS = ("preprocessed", "segmentation_*", "detection_*", "colocalization_*")
RESULT_FILES = ("alignment.npy", "summary.csv", "summary_cells.csv", ".gpu_complete")


def _without_folder(value: Any) -> Any:
    """Keep only the file name of paths: a moved model is still the same model."""
    if isinstance(value, (list, tuple)):
        return [_without_folder(item) for item in value]
    return os.path.basename(value.rstrip("/")) if isinstance(value, str) else value


def _checksum(path: str | os.PathLike) -> str:
    """SHA-256 of a file, read in pieces: Cellpose weights have more than 1 GB."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while piece := file.read(2**20):
            digest.update(piece)
    return digest.hexdigest()


def _checksums(models: str | list[str | None]) -> list[str | None]:
    """Checksum of each model file; None for names that are no file."""
    return [
        _checksum(model) if model and os.path.isfile(model) else None
        for model in ([models] if isinstance(models, str) else models or [])
    ]


def _cellpose_weights(config: dict[str, Any]) -> dict[str, str]:
    """Checksums of the weights that Cellpose takes by itself when the config names no model.

    Which of the two files it takes depends on its version.
    """
    uses_own_weights = config["brains_enabled"] or (
        not config["cellpose_models"]
        and (config["selection"] == "cyto" or config["method_nuclei"] == "cellpose")
    )
    if not uses_own_weights:
        return {}
    folder = Path(os.environ["CELLPOSE_LOCAL_MODELS_PATH"])
    return {
        name: _checksum(folder / name)
        for name in ("cpsam", "cpsam_v2") if (folder / name).is_file()
    }


def add_downloaded_weights(config: dict[str, Any]) -> None:
    """Complete the record with the weights that Cellpose downloaded while it ran.

    Runs after every run, also a failed one: its finished segmentations are used again.
    """
    record = Path(config["output_path"]) / RESULTS_RECORD
    run = json.loads(record.read_text())
    run["cellpose"] = _cellpose_weights(config) | run["cellpose"]
    record.write_text(json.dumps(run, indent=2))


def _image_sizes(folder: str, file_ext: str) -> dict[str, int]:
    """Bytes of each input image. An .nd file is only text, so its channel files count as well."""
    sizes = {}
    for path in glob.glob(os.path.join(glob.escape(folder), "**", f"*.{file_ext}"), recursive=True):
        files = [path]
        if file_ext == "nd":
            files += glob.glob(f"{glob.escape(path[:-len('.nd')])}_w*")
        name = os.path.basename(path).replace(f".{file_ext}", "")
        sizes[name] = sum(os.path.getsize(file) for file in files)
    return sizes


def _describe_run(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Settings, models and images of this run, in the form they have in the saved record.

    "image_names" are the images of this run, "images" the sizes of all that ever were there.
    """
    options = [key for section in koopa.config.CONFIGS.values() for key in section]
    record = {
        "settings": {
            key: _without_folder(config[key])
            for key in options if key not in ("input_path", "output_path")
        },
        "models": {
            key: _checksums(config[key])
            for key in ("alignment_model", "detect_models", "cellpose_models", "sego_models")
            if key != "alignment_model" or config["alignment_enabled"]
        },
        "cellpose": _cellpose_weights(config),
        "images": _image_sizes(config["input_path"], config["file_ext"]),
    }
    record["image_names"] = sorted(record["images"])
    return json.loads(json.dumps(record, default=str))


def _has_results(output: Path, name: str) -> bool:
    """Check if a step has finished for this image."""
    return any(
        any(output.glob(f"{folder}/{glob.escape(name)}{extension}"))
        for folder in RESULT_FOLDERS for extension in (".tif", ".parq")
    )


def _check_same_results(output: Path, run: dict[str, dict[str, Any]]) -> None:
    """Stop if the output folder has results that this run would not make.

    Luigi keeps every finished file, so a change would reach only a part of the results.
    """
    if not any(any(output.glob(pattern)) for pattern in RESULT_FOLDERS + RESULT_FILES):
        return
    record = output / RESULTS_RECORD
    if not record.exists():
        raise SystemExit(
            f"The settings that made the results in {output} are not known: "
            f"{RESULTS_RECORD} is missing (version 0.1.1 and older did not write it).\n"
            "Set output_path to a new output folder."
        )
    before = json.loads(record.read_text())
    changed = [
        f"  {key}: {before['settings'].get(key)} -> {value}"
        for key, value in run["settings"].items() if before["settings"].get(key) != value
    ]
    changed += [
        f"  {key}: same name, but not the same model file"
        for key, checksums in run["models"].items() if before["models"].get(key) != checksums
    ]
    changed += [
        f"  Cellpose weights {name}: not the same file"
        for name, checksum in run["cellpose"].items()
        if before["cellpose"].get(name, checksum) != checksum
    ]
    # Without a summary, images may come and go, and a broken one may be exported again
    summary = (output / "summary.csv").exists()
    if summary:
        names_before, names = set(before["image_names"]), set(run["image_names"])
        changed += [f"  image {name}: removed" for name in sorted(names_before - names)]
        changed += [f"  image {name}: added" for name in sorted(names - names_before)]
    changed += [
        f"  image {name}: same name, but not the same file size"
        for name, size in run["images"].items()
        if before["images"].get(name, size) != size
        and (summary or _has_results(output, name))
    ]
    if changed:
        raise SystemExit(
            f"The results in {output} were made from something else:\n"
            + "\n".join(changed)
            + "\nSet output_path to a new output folder, or undo these changes."
        )
    # Images and weights that are away now may come back
    for files in ("images", "cellpose"):
        run[files] = before[files] | run[files]


def set_configuration(path: str | os.PathLike) -> None:
    """Load the config for all tasks and save it in the output folder.

    Stops when that folder has results of other settings, models or images.
    """
    cfg = _load_configuration(path)
    config = koopa.config.flatten_config(cfg)

    # A shared folder with Cellpose models is set with CELLPOSE_MODELS_PATH
    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = (
        os.environ.get("CELLPOSE_MODELS_PATH") or os.path.expanduser("~/.cellpose")
    )

    output = Path(config["output_path"])
    run = _describe_run(config)
    _check_same_results(output, run)
    koopa.io.save_config(output / "koopa.cfg", koopa.config.add_versioning(cfg))
    (output / RESULTS_RECORD).write_text(json.dumps(run, indent=2))

    # Set luigi config
    luigi_config = luigi.configuration.get_config()

    # Ensure core section exists
    if not luigi_config.has_section("core"):
        luigi_config.add_section("core")

    for key, value in config.items():
        luigi_config.set("core", key, str(value))

    # Store config path in environment variable so worker processes can reload it
    os.environ["KOOPA_CONFIG_PATH"] = str(path)


def get_configuration() -> dict[str, Any]:
    config = {}
    luigi_config = luigi.configuration.get_config()

    # Check if core section exists
    if "core" not in luigi_config:
        # Worker process: try to reload config from environment variable
        config_path = os.environ.get("KOOPA_CONFIG_PATH")
        if config_path and os.path.exists(config_path):
            # Reload configuration in worker process
            cfg = _load_configuration(config_path)
            config_dict = koopa.config.flatten_config(cfg)

            # Set luigi config in this worker
            if not luigi_config.has_section("core"):
                luigi_config.add_section("core")

            for key, value in config_dict.items():
                luigi_config.set("core", key, str(value))
        else:
            raise RuntimeError(
                "Luigi configuration not initialized. "
                "set_configuration() must be called before creating tasks, "
                "or KOOPA_CONFIG_PATH environment variable must be set."
            )

    import ast

    for key, value in luigi_config["core"].items():
        try:
            config[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            config[key] = value
    return config


class FailureReport(luigi.Task):
    """Base of all tasks: reports the cause of a failure to the main process."""

    def on_failure(self, exception):
        """Tell the main process whether a model of another environment caused the failure."""
        file_tracker.mark_task_failure(is_model_load_error(exception))
        return super().on_failure(exception)


class LuigiFileTask(FailureReport):
    FileID = luigi.Parameter()
    gpu = luigi.BoolParameter(default=False, significant=False)
    skip_incompatible = luigi.BoolParameter(default=False, significant=False)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = get_configuration()
        self.config["gpu"] = self.gpu
        # Use consistent logger naming based on task class name
        task_name = self.__class__.__name__.lower()
        self.logger = get_logger(task_name)
        # Ensure logging is configured for worker processes
        self._setup_worker_logging()

    def _setup_worker_logging(self):
        """Configure logging for worker processes."""
        logger = logging.getLogger(LOGGER_NAME)
        if not logger.handlers:
            # Worker process doesn't have logging configured
            # Use append=True so workers don't overwrite main process logs
            set_logging(output_path=self.config.get("output_path"), verbose=False, append=True)


def get_environment_info() -> dict[str, Any]:
    """Get detailed environment information."""
    info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "virtual_env": None,
        "packages": {},
    }

    # Detect virtual environment type
    if os.environ.get("VIRTUAL_ENV"):
        if "uv" in os.environ.get("VIRTUAL_ENV", ""):
            info["virtual_env"] = "uv"
        else:
            info["virtual_env"] = "venv"
    elif os.environ.get("CONDA_DEFAULT_ENV"):
        info["virtual_env"] = f"conda ({os.environ.get('CONDA_DEFAULT_ENV')})"

    # Check for ML packages and dependencies
    packages_to_check = [
        ("tensorflow", "tf"),
        ("keras", None),
        ("torch", None),
        ("cellpose", None),
        ("deepblink", "pink"),
        ("segmentation_models", "sm"),
        # Image reading/processing
        ("czifile", None),
        ("nd2reader", None),
        ("tifffile", None),
        ("bioformats", None),
        ("aicsimageio", None),
        # Data processing
        ("numpy", "np"),
        ("pandas", "pd"),
        ("scikit-image", "skimage"),
        ("scipy", None),
        ("h5py", None),
        ("pyarrow", None),
        # Koopa dependencies
        ("trackpy", None),
        ("pystackreg", None),
        ("numba", None),
    ]

    # Suppress noisy imports (like cellpose banner) during version checking
    with suppress_stdout():
        for package_name, import_name in packages_to_check:
            try:
                if import_name:
                    module = __import__(import_name)
                else:
                    module = __import__(package_name)

                if hasattr(module, "__version__"):
                    info["packages"][package_name] = module.__version__
                else:
                    info["packages"][package_name] = "installed (version unknown)"
            except ImportError:
                info["packages"][package_name] = None

        # Special handling for TensorFlow/Keras version detection
        try:
            import tensorflow as tf

            info["packages"]["tensorflow"] = tf.__version__
            if hasattr(tf, "keras"):
                info["packages"]["keras"] = (
                    tf.keras.__version__
                    if hasattr(tf.keras, "__version__")
                    else "integrated with TF"
                )
        except ImportError:
            pass

    return info


def format_environment_info(info: dict[str, Any] | None = None) -> str:
    """Format environment information for display."""
    if info is None:
        info = get_environment_info()

    lines = [
        "=" * 50,
        "Koopa-Luigi Environment Information",
        "=" * 50,
        f"Python: {info['python_version']}",
        f"Platform: {info['platform']}",
        f"Virtual Environment: {info['virtual_env'] or 'None detected'}",
        "",
        "Installed Packages:",
    ]

    for package, version in info["packages"].items():
        if version:
            lines.append(f"  {package}: {version}")
        else:
            lines.append(f"  {package}: not installed")

    lines.append("=" * 50)
    return "\n".join(lines)


class LuigiTask(FailureReport):
    skip_incompatible = luigi.BoolParameter(default=False, significant=False)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = get_configuration()
        # Use consistent logger naming based on task class name
        task_name = self.__class__.__name__.lower()
        self.logger = get_logger(task_name)
