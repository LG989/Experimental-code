import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from PyEMD import CEEMDAN

INPUT_FILE = r""

OUTPUT_DIR = r""


TIME_COLUMN = "Time"

WINDOW_SIZE = 96
SAMPLING_INTERVAL = 30
CEEMDAN_TRIALS = 100
REMOVE_LOW_ENERGY_IMFS = 5
NOISE_SEED = 2026
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
N_JOBS = 8


def read_csv_robust(path):

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "gb18030"
    ]:

        try:

            df = pd.read_csv(
                path,
                encoding=encoding
            )

            print(
                f"CSV encoding: {encoding}"
            )

            return df

        except UnicodeDecodeError:
            pass

    raise RuntimeError(
        "Unable to read CSV."
    )

def ceemdan_reconstruct_one_window(signal):

    f = np.asarray(
        signal,
        dtype=np.float64
    )

    if not np.all(np.isfinite(f)):

        raise ValueError(
            "NaN or Inf detected "
            "in CEEMDAN window."
        )

    if np.std(f) < 1e-12:

        return f.copy()

    ceemdan = CEEMDAN(
        trials=CEEMDAN_TRIALS,
        parallel=False
    )

    ceemdan.noise_seed(
        NOISE_SEED
    )

    imfs = ceemdan.ceemdan(
        f
    )

    imfs = np.asarray(
        imfs,
        dtype=np.float64
    )

    if imfs.ndim == 1:
        imfs = imfs.reshape(
            1, -1
        )

    n_imfs = imfs.shape[0]

    energies = np.sum(
        imfs ** 2,
        axis=1
    )

    n_remove = min(
        REMOVE_LOW_ENERGY_IMFS,
        max(
            n_imfs - 1,
            0
        )
    )

    if n_remove == 0:

        reconstructed = np.sum(
            imfs,
            axis=0
        )

        return reconstructed

    remove_idx = np.argsort(
        energies
    )[:n_remove]

    keep_mask = np.ones(
        n_imfs,
        dtype=bool
    )

    keep_mask[
        remove_idx
    ] = False

    reconstructed = np.sum(
        imfs[
            keep_mask,
            :
        ],
        axis=0
    )

    return reconstructed

def causal_ceemdan_series(
        values,
        column_name="",
        window_size=96
):

    x = np.asarray(
        values,
        dtype=np.float64
    )

    if not np.all(
        np.isfinite(x)
    ):

        bad = np.where(
            ~np.isfinite(x)
        )[0]

        raise ValueError(
            f"{column_name}: "
            f"NaN/Inf at "
            f"{bad[:10].tolist()}"
        )

    n = len(x)

    y = x.copy()

    if n < window_size:
        return y

    for t in range(
        window_size - 1,
        n
    ):

        left = (
            t - window_size + 1
        )

        window = x[
            left:t + 1
        ]

        reconstructed = (
            ceemdan_reconstruct_one_window(
                window
            )
        )

        y[t] = reconstructed[-1]

    print(
        f"[Finished] {column_name}"
    )

    return y

def main():

    start_time = time.time()

    input_path = Path(
        INPUT_FILE
    )

    output_dir = Path(
        OUTPUT_DIR
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    data = read_csv_robust(
        input_path
    )

    print(
        f"Rows = {len(data)}"
    )

    print(
        f"Columns = {len(data.columns)}"
    )

    process_columns = (
        data
        .select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )

    if TIME_COLUMN in process_columns:
        process_columns.remove(
            TIME_COLUMN
        )

    print(
        f"Variables = {len(process_columns)}"
    )

    print(
        f"Window = {WINDOW_SIZE}"
    )

    print(
        f"Historical duration = "
        f"{WINDOW_SIZE * SAMPLING_INTERVAL / 60:.1f} min"
    )

    print(
        f"CEEMDAN trials = "
        f"{CEEMDAN_TRIALS}"
    )


    results = Parallel(
        n_jobs=N_JOBS,
        backend="loky",
        verbose=10,
        batch_size=1
    )(
        delayed(
            causal_ceemdan_series
        )(
            data[col].to_numpy(
                dtype=np.float64
            ),
            column_name=col,
            window_size=WINDOW_SIZE
        )
        for col in process_columns
    )

    denoised = data.copy()

    for col, result in zip(
        process_columns,
        results
    ):
        denoised[col] = result


    n = len(
        denoised
    )

    train_end = int(
        n * TRAIN_RATIO
    )

    val_end = int(
        n * (
            TRAIN_RATIO
            + VAL_RATIO
        )
    )

    train_df = (
        denoised
        .iloc[:train_end]
        .copy()
    )

    val_df = (
        denoised
        .iloc[
            train_end:val_end
        ]
        .copy()
    )

    test_df = (
        denoised
        .iloc[val_end:]
        .copy()
    )

    prefix = (
        "CEEMDAN_causal_w96_all"
    )

    full_path = (
        output_dir /
        f"{prefix}_full.csv"
    )

    train_path = (
        output_dir /
        f"{prefix}_train.csv"
    )

    val_path = (
        output_dir /
        f"{prefix}_val.csv"
    )

    test_path = (
        output_dir /
        f"{prefix}_test.csv"
    )

    denoised.to_csv(
        full_path,
        index=False,
        encoding="utf-8-sig"
    )

    train_df.to_csv(
        train_path,
        index=False,
        encoding="utf-8-sig"
    )

    val_df.to_csv(
        val_path,
        index=False,
        encoding="utf-8-sig"
    )

    test_df.to_csv(
        test_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # metadata
    # --------------------------------------------------------

    metadata = {

        "window_size":
            WINDOW_SIZE,

        "sampling_interval_seconds":
            SAMPLING_INTERVAL,

        "ceemdan_trials":
            CEEMDAN_TRIALS,

        "remove_low_energy_imfs":
            REMOVE_LOW_ENERGY_IMFS,

        "noise_seed":
            NOISE_SEED,

        "causal_rule":
            "Only x[t-95:t+1] is used "
            "and only reconstructed[-1] "
            "is retained.",

        "energy_rule":
            "Compute sum(IMF_i^2), "
            "remove five lowest-energy IMFs "
            "and reconstruct with "
            "remaining IMFs.",

        "warmup":
            "First 95 samples retain "
            "raw values."
    }

    with open(
        output_dir /
        f"{prefix}_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("=" * 60)

    print(
        f"Full:  {full_path}"
    )

    print(
        f"Train: {train_path}"
    )

    print(
        f"Val:   {val_path}"
    )

    print(
        f"Test:  {test_path}"
    )

    print(
        f"Elapsed = "
        f"{(time.time() - start_time) / 60:.2f} min"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()