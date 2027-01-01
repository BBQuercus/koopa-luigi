from __future__ import annotations

import gc
import os
import sys
import warnings
import logging

# Suppress noisy output before importing ML libraries
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CELLPOSE_QUIET"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore", message=".*Compiled the loaded model.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Suppress absl logging
logging.getLogger("absl").setLevel(logging.CRITICAL)

# Suppress Keras progress bars
try:
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    if hasattr(tf.keras.utils, "disable_interactive_logging"):
        tf.keras.utils.disable_interactive_logging()
except (ImportError, AttributeError):
    pass

import deepblink as pink
import koopa.colocalize
import koopa.detect
import koopa.io
import koopa.track
import luigi
import numpy as np
import pandas as pd

from .util import (
    LuigiFileTask,
    ModelLoadError,
    is_skipped,
    is_version_mismatch,
    log_timing,
    mark_skipped,
)
from .preprocess import Preprocess


class Detect(LuigiFileTask):
    """Task to run deepblink for spot detection."""

    index_list = luigi.IntParameter()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.index_channel = self.config["detect_channels"][self.index_list]

    def requires(self):
        return Preprocess(self.FileID)

    def output(self):
        fname_out = os.path.join(
            self.config["output_path"],
            f"detection_raw_c{self.index_channel}",
            f"{self.FileID}.parq",
        )
        return luigi.LocalTarget(fname_out)

    def run(self):
        model_path = self.config["detect_models"][self.index_list]
        model_name = os.path.basename(model_path)

        self.logger.info(
            f"[{self.FileID}] Detecting spots in channel {self.index_channel}"
        )

        # Load image
        with log_timing(self.logger, "image loading", self.FileID):
            image = koopa.io.load_image(self.input().path)

        # Load model
        try:
            with log_timing(self.logger, f"model loading ({model_name})", self.FileID):
                model = pink.io.load_model(model_path)
        except (TypeError, KeyError, Exception) as e:
            error_msg = str(e)

            is_compatibility_issue = is_version_mismatch(error_msg)

            if self.skip_incompatible:
                self.logger.warning(
                    f"[{self.FileID}] Skipping channel {self.index_channel}: "
                    f"model '{model_name}' incompatible with current environment"
                )
                df = pd.DataFrame(columns=["x", "y", "z", "probability"])
                df.insert(loc=0, column="FileID", value=self.FileID)
                mark_skipped(self.output().path)
                koopa.io.save_parquet(self.output().path, df)
                return

            # Detailed error message
            self.logger.error("=" * 60)
            self.logger.error(f"  Model Load Failed: {model_name}")
            self.logger.error("=" * 60)
            self.logger.error(f"File: {self.FileID}")
            self.logger.error(f"Channel: {self.index_channel}")
            self.logger.error(f"Model path: {model_path}")
            self.logger.error(f"Error: {error_msg[:200]}")

            if is_compatibility_issue:
                self.logger.error("")
                self.logger.error(
                    "This appears to be a Keras/TensorFlow version mismatch."
                )
                self.logger.error("The model was likely created with an older version.")
                self.logger.error("")
                self.logger.error("Solutions:")
                self.logger.error("  1. Add --skip-incompatible to skip this model")
                self.logger.error(
                    "  2. Use ./run_legacy.sh for TensorFlow 2.13 environment"
                )
                self.logger.error("  3. Retrain the model with your current TF version")
            self.logger.error("=" * 60)
            raise ModelLoadError(f"{model_name}: {error_msg}") from e

        # Run detection
        with log_timing(self.logger, "spot detection", self.FileID):
            df = koopa.detect.detect_image(
                image,
                self.index_channel,
                model,
                self.config["refinement_radius"],
            )

        df.insert(loc=0, column="FileID", value=self.FileID)
        koopa.io.save_parquet(self.output().path, df)

        self.logger.info(
            f"[{self.FileID}] Channel {self.index_channel}: detected {len(df)} spots"
        )
        del image, model
        gc.collect()


class Track(LuigiFileTask):
    """Task to track spots in 3D/2D+T."""

    index_list = luigi.IntParameter()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.index_channel = self.config["detect_channels"][self.index_list]

    def requires(self):
        return Detect(
            FileID=self.FileID,
            index_list=self.index_list,
            skip_incompatible=self.skip_incompatible,
        )

    def output(self):
        fname_out = os.path.join(
            self.config["output_path"],
            f"detection_final_c{self.index_channel}",
            f"{self.FileID}.parq",
        )
        return luigi.LocalTarget(fname_out)

    def run(self):
        self.logger.info(
            f"[{self.FileID}] Tracking spots in channel {self.index_channel}"
        )

        with log_timing(self.logger, "tracking", self.FileID):
            df = koopa.io.load_parquet(self.input().path)

            if len(df) == 0:
                self.logger.warning(
                    f"[{self.FileID}] No spots to track in channel {self.index_channel}"
                )
                koopa.io.save_parquet(self.output().path, df)
                return

            track = koopa.track.track(
                df,
                self.config["search_range"],
                self.config["gap_frames"],
                self.config["min_length"],
            )
            if self.config["do_3d"]:
                # NMS: keep only the brightest z-plane per particle.
                # koopa.track.link_brightest_particles is broken — it re-adds
                # all unlinked raw detections, inflating the final count.
                track = (
                    track.sort_values("mass", ascending=False)
                    .drop_duplicates(subset="particle", keep="first")
                )
            if self.config["subtract_drift"]:
                track = koopa.track.subtract_drift(track)
            track = koopa.track.clean_particles(track)

        koopa.io.save_parquet(self.output().path, track)

        n_tracks = track["particle"].nunique() if "particle" in track.columns else 0
        self.logger.info(
            f"[{self.FileID}] Channel {self.index_channel}: {n_tracks} tracks from {len(df)} spots"
        )


def _spots_without_partner(
    task: ColocalizeFrame | ColocalizeTrack, df_reference: pd.DataFrame, df_transform: pd.DataFrame
) -> pd.DataFrame | None:
    """Spots of the other channel if one of the pair was skipped (--skip-incompatible), else None.

    The partner column stays empty: whether these spots colocalize is unknown.
    """
    skipped = [
        channel
        for channel in (task.channel_reference, task.channel_transform)
        if is_skipped(task.config["output_path"], channel, task.FileID)
    ]
    if not skipped:
        return None
    task.logger.warning(
        f"[{task.FileID}] No colocalization {task.name}: channel {skipped[0]} was skipped"
    )
    df = df_reference if len(df_reference) else df_transform
    return df.assign(**{f"coloc_particle_{task.name}": np.nan})


class ColocalizeFrame(LuigiFileTask):
    """Task to colocalize spots between frames."""

    index_reference = luigi.IntParameter()
    index_transform = luigi.IntParameter()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # index_reference/index_transform are image channel indices from coloc_channels
        self.channel_reference = self.index_reference
        self.channel_transform = self.index_transform
        self.name = f"{self.channel_reference}-{self.channel_transform}"
        # Convert to indices into detect_channels for Detect/Track tasks
        detect_channels = self.config["detect_channels"]
        self._idx_reference = detect_channels.index(self.channel_reference)
        self._idx_transform = detect_channels.index(self.channel_transform)

    def requires(self):
        skip = self.skip_incompatible
        if self.config["do_3d"]:
            return [
                Track(
                    FileID=self.FileID,
                    index_list=self._idx_reference,
                    skip_incompatible=skip,
                ),
                Track(
                    FileID=self.FileID,
                    index_list=self._idx_transform,
                    skip_incompatible=skip,
                ),
            ]
        return [
            Detect(
                FileID=self.FileID,
                index_list=self._idx_reference,
                skip_incompatible=skip,
            ),
            Detect(
                FileID=self.FileID,
                index_list=self._idx_transform,
                skip_incompatible=skip,
            ),
        ]

    def output(self):
        fname_out = os.path.join(
            self.config["output_path"],
            f"colocalization_{self.name}",
            f"{self.FileID}.parq",
        )
        return luigi.LocalTarget(fname_out)

    def run(self):
        self.logger.info(
            f"[{self.FileID}] Colocalizing channels {self.channel_reference} ↔ {self.channel_transform}"
        )

        with log_timing(self.logger, "colocalization", self.FileID):
            df_reference = koopa.io.load_parquet(self.input()[0].path)
            df_transform = koopa.io.load_parquet(self.input()[1].path)

            if len(df_reference) == 0 or len(df_transform) == 0:
                self.logger.warning(
                    f"[{self.FileID}] Empty input for colocalization "
                    f"(ref: {len(df_reference)}, transform: {len(df_transform)} spots)"
                )

            for spots in (df_reference, df_transform):
                spots[f"particle_{self.name}"] = spots.index + 1
            df = _spots_without_partner(self, df_reference, df_transform)
            if df is None:
                df = koopa.colocalize.colocalize_frames(
                    df_reference,
                    df_transform,
                    self.name,
                    self.config["z_distance"] if self.config["do_3d"] else 1,
                    self.config["distance_cutoff"],
                )

        koopa.io.save_parquet(self.output().path, df)
        self.logger.info(
            f"[{self.FileID}] Colocalization {self.name}: {len(df)} pairs found"
        )


class ColocalizeTrack(LuigiFileTask):
    """Task to colocalize spots between tracks."""

    index_reference = luigi.IntParameter()
    index_transform = luigi.IntParameter()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # index_reference/index_transform are image channel indices from coloc_channels
        self.channel_reference = self.index_reference
        self.channel_transform = self.index_transform
        self.name = f"{self.channel_reference}-{self.channel_transform}"
        # Convert to indices into detect_channels for Track tasks
        detect_channels = self.config["detect_channels"]
        self._idx_reference = detect_channels.index(self.channel_reference)
        self._idx_transform = detect_channels.index(self.channel_transform)

    def requires(self):
        return [
            Track(
                FileID=self.FileID,
                index_list=self._idx_reference,
                skip_incompatible=self.skip_incompatible,
            ),
            Track(
                FileID=self.FileID,
                index_list=self._idx_transform,
                skip_incompatible=self.skip_incompatible,
            ),
        ]

    def output(self):
        fname_out = os.path.join(
            self.config["output_path"],
            f"colocalization_{self.name}",
            f"{self.FileID}.parq",
        )
        return luigi.LocalTarget(fname_out)

    def run(self):
        self.logger.info(
            f"[{self.FileID}] Colocalizing tracks {self.channel_reference} ↔ {self.channel_transform}"
        )

        with log_timing(self.logger, "track colocalization", self.FileID):
            df_reference = koopa.io.load_parquet(self.input()[0].path)
            df_transform = koopa.io.load_parquet(self.input()[1].path)

            if len(df_reference) == 0 or len(df_transform) == 0:
                self.logger.warning(
                    f"[{self.FileID}] Empty input for track colocalization "
                    f"(ref: {len(df_reference)}, transform: {len(df_transform)} tracks)"
                )

            # koopa counts tracks from 0 here; save them like ColocalizeFrame: from 1, 0 = none
            particle, partner = f"particle_{self.name}", f"coloc_particle_{self.name}"
            for tracks in (df_reference, df_transform):
                tracks[particle] = tracks["particle"] if len(tracks) else 0
            df = _spots_without_partner(self, df_reference, df_transform)
            if df is None:
                df = koopa.colocalize.colocalize_tracks(
                    df_reference,
                    df_transform,
                    self.name,
                    self.config["min_frames"] - 1,  # koopa wants more frames than this
                    self.config["distance_cutoff"],
                )
                df[partner] = (df[partner] + 1).fillna(0).astype(int)
            df[particle] += 1

        koopa.io.save_parquet(self.output().path, df)
        self.logger.info(
            f"[{self.FileID}] Track colocalization {self.name}: {len(df)} pairs found"
        )
