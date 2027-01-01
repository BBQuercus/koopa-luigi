"""Run koopa-luigi in this process with stand-in spot models: `pipeline_run.py <koopa-luigi args>`.

A model file names the environment that can load it: "any" or "modern" (KOOPA_TEST_ENV=modern).
"modern, reworded" fails like deepblink does, without a word about Keras; "crash" ends the process.
KOOPA_TEST_NO_PARQUET=1 takes the Parquet engines away. KOOPA_TEST_CELLPOSE=1 replaces Cellpose by
Otsu, which also saves weights if there are none, like the download of Cellpose.
Loaded models find the bright pixels. Segmentation, tracking and merging are the real ones.
"""

import os
import sys

import deepblink
import koopa.detect
import numpy as np
import pandas as pd


def load_model(path):
    with open(path) as file:
        environment, _, reworded = file.read().partition(", ")
        if environment == "crash":
            os._exit(1)
        if environment not in ("any", os.environ.get("KOOPA_TEST_ENV")):
            if reworded:
                raise ValueError(f"Model '{path}' could not be imported.")
            raise TypeError("Unrecognized keyword arguments: ['trainable']")


def detect_image(image, index_channel, model, _refinement_radius):
    channel = image[index_channel]
    planes = channel[None] if channel.ndim == 2 else channel
    frame, y, x = np.nonzero(planes > 60_000)
    df = pd.DataFrame({"frame": frame, "y": y * 1.0, "x": x * 1.0})
    for column in ("mass", "size", "eccentricity", "signal", "raw_mass", "ep"):
        df[column] = 1.0
    return df.assign(channel=index_channel)


if os.environ.get("KOOPA_TEST_NO_PARQUET"):
    sys.modules["pyarrow"] = sys.modules["fastparquet"] = None
if os.environ.get("KOOPA_TEST_CELLPOSE"):
    import koopa.segment_cells

    def segment_cellpose(image, **_options):
        weights = os.path.join(os.environ["CELLPOSE_LOCAL_MODELS_PATH"], "cpsam")
        if not os.path.exists(weights):
            with open(weights, "w") as file:
                file.write("downloaded")
        return koopa.segment_cells.segment_otsu(image, 3, 100, 50)

    koopa.segment_cells.segment_cellpose = segment_cellpose
deepblink.io.load_model = load_model
koopa.detect.detect_image = detect_image

from src.cli import main  # noqa: E402

sys.argv[0] = "koopa-luigi"
main()
