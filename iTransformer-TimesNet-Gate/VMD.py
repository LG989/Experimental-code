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
from vmdpy import VMD

INPUT_FILE = r""

OUTPUT_DIR = r""

TIME_COLUMN = "Time"

WINDOW_SIZE = 96

SAMPLING_INTERVAL = 30

VMD_ALPHA = 96
VMD_TAU = 0.0
VMD_K = 4
VMD_DC = 0
VMD_INIT = 1
VMD_TOL = 1e-7

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20

N_JOBS = 16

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


def safe_corrcoef(x, y, eps=1e-12):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    if np.std(x) < eps:
        return 0.0

    if np.std(y) < eps:
        return 0.0

    r = np.corrcoef(
        x,
        y
    )[0, 1]

    if not np.isfinite(r):
        return 0.0

    return float(r)

def vmd_reconstruct_one_window(signal):

    f = np.asarray(
        signal,
        dtype=np.float64
    )

    if not np.all(np.isfinite(f)):
        raise ValueError(
            "NaN or Inf detected in VMD window."
        )

    # 常数窗口直接保留
    if np.std(f) < 1e-12:
        return f.copy()

    u, _, _ = VMD(
        f,
        VMD_ALPHA,
        VMD_TAU,
        VMD_K,
        VMD_DC,
        VMD_INIT,
        VMD_TOL
    )

    correlations = np.array(
        [
            safe_corrcoef(
                f,
                u[k]
            )
            for k in range(u.shape[0])
        ],
        dtype=np.float64
    )

    r_max = float(
        np.max(correlations)
    )

    denominator = (
        10.0 * r_max - 3.0
    )

    if abs(denominator) < 1e-12:
        threshold = r_max
    else:
        threshold = (
            r_max / denominator
        )

    selected_corr = correlations[
        correlations >= threshold
    ]

    n_selected = len(
        selected_corr
    )

    if n_selected == 0:
        n_selected = 1

    n_selected = min(
        n_selected,
        u.shape[0]
    )

    reconstructed = np.sum(
        u[:n_selected, :],
        axis=0
    )

    return reconstructed


def causal_vmd_series(
        values,
        column_name="",
        window_size=96
):

    x = np.asarray(
        values,
        dtype=np.float64
    )

    if not np.all(np.isfinite(x)):

        bad = np.where(
            ~np.isfinite(x)
        )[0]

        raise ValueError(
            f"{column_name}: NaN/Inf at "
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
            vmd_reconstruct_one_window(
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

    results = Parallel(
        n_jobs=N_JOBS,
        backend="loky",
        verbose=10
    )(
        delayed(
            causal_vmd_series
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

    n = len(denoised)

    train_end = int(
        n * TRAIN_RATIO
    )

    val_end = int(
        n * (
            TRAIN_RATIO
            + VAL_RATIO
        )
    )

    train_df = denoised.iloc[
        :train_end
    ].copy()

    val_df = denoised.iloc[
        train_end:val_end
    ].copy()

    test_df = denoised.iloc[
        val_end:
    ].copy()

    prefix = "VMD_causal_w96_all"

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

    metadata = {
        "window_size": WINDOW_SIZE,
        "sampling_interval_seconds":
            SAMPLING_INTERVAL,
        "VMD_ALPHA": VMD_ALPHA,
        "VMD_K": VMD_K,
        "VMD_TAU": VMD_TAU,
        "VMD_DC": VMD_DC,
        "VMD_INIT": VMD_INIT,
        "VMD_TOL": VMD_TOL,
        "causal_rule":
            "Only x[t-95:t+1] is used and "
            "only reconstructed[-1] is retained.",
        "warmup":
            "First 95 samples retain raw values."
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