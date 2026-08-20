import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

INPUT_FILE = r""

OUTPUT_DIR =r""


TARGET_COLUMN = "NOx"
TIME_COLUMN = "Time"

CORR_THRESHOLD = 0.95

TOP_K = 30

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20

RF_N_ESTIMATORS = 500
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_SPLIT = 2
RF_MIN_SAMPLES_LEAF = 1
RF_MAX_FEATURES = 1.0

RANDOM_STATE = 42
N_JOBS = -1

def read_csv_robust(path):

    encodings = [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "gb18030"
    ]

    for encoding in encodings:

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
            continue

    raise RuntimeError(
        "无法识别 CSV 编码。"
    )

def pearson_redundancy_filter(
        X_train,
        y_train,
        threshold=0.95
):

    feature_corr = X_train.corr(
        method="pearson"
    )

    target_corr = {}

    for col in X_train.columns:

        r = X_train[col].corr(
            y_train,
            method="pearson"
        )

        if pd.isna(r):
            r = 0.0

        target_corr[col] = abs(r)


    ordered_features = sorted(
        X_train.columns,
        key=lambda x: target_corr[x],
        reverse=True
    )

    kept_features = []
    dropped_records = []


    for feature in ordered_features:

        should_drop = False

        for kept in kept_features:

            r_pair = feature_corr.loc[
                feature,
                kept
            ]

            if pd.isna(r_pair):
                r_pair = 0.0

            if abs(r_pair) > threshold:

                should_drop = True

                dropped_records.append(
                    {
                        "Dropped_Feature":
                            feature,

                        "Retained_Feature":
                            kept,

                        "Feature_Feature_Correlation":
                            r_pair,

                        "Abs_Feature_Feature_Correlation":
                            abs(r_pair),

                        "Dropped_Target_Correlation":
                            target_corr[feature],

                        "Retained_Target_Correlation":
                            target_corr[kept]
                    }
                )

                break

        if not should_drop:

            kept_features.append(
                feature
            )


    dropped_df = pd.DataFrame(
        dropped_records
    )


    target_corr_df = pd.DataFrame({

        "Feature":
            list(target_corr.keys()),

        "Abs_Correlation_with_NOx":
            list(target_corr.values())

    })

    target_corr_df = (
        target_corr_df
        .sort_values(
            "Abs_Correlation_with_NOx",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    return (
        kept_features,
        dropped_df,
        feature_corr,
        target_corr_df
    )


def main():

    output_dir = Path(
        OUTPUT_DIR
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    df = read_csv_robust(
        INPUT_FILE
    )

    print("\n" + "=" * 80)
    print("原始数据")
    print("=" * 80)

    print(
        f"样本数：{len(df)}"
    )

    print(
        f"总列数：{len(df.columns)}"
    )


    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            f"未找到目标变量：{TARGET_COLUMN}"
        )


    feature_columns = []

    for col in df.columns:

        if col == TARGET_COLUMN:
            continue

        if col == TIME_COLUMN:
            continue

        if pd.api.types.is_numeric_dtype(
            df[col]
        ):
            feature_columns.append(
                col
            )

    print(
        f"候选输入变量数：{len(feature_columns)}"
    )

    n = len(df)

    train_end = int(
        n * TRAIN_RATIO
    )

    val_end = int(
        n * (
            TRAIN_RATIO
            + VAL_RATIO
        )
    )

    train_df = df.iloc[
        :train_end
    ].copy()

    val_df = df.iloc[
        train_end:val_end
    ].copy()

    test_df = df.iloc[
        val_end:
    ].copy()

    print("\n数据划分：")

    print(
        f"Train = {len(train_df)}"
    )

    print(
        f"Val   = {len(val_df)}"
    )

    print(
        f"Test  = {len(test_df)}"
    )


    X_train = train_df[
        feature_columns
    ].copy()

    y_train = train_df[
        TARGET_COLUMN
    ].copy()

    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X_train.isna().any().any():

        bad_cols = (
            X_train.columns[
                X_train.isna().any()
            ]
            .tolist()
        )

        raise ValueError(
            "以下变量存在 NaN / Inf：\n"
            + "\n".join(
                bad_cols
            )
        )

    if (
        y_train.isna().any()
        or
        np.isinf(y_train).any()
    ):

        raise ValueError(
            "NOx中存在NaN或Inf。"
        )

    print("\n" + "=" * 80)

    print(
        f"开始 Pearson 高相关变量筛选，"
        f"阈值 = {CORR_THRESHOLD}"
    )

    print("=" * 80)

    (
        retained_features,
        dropped_df,
        corr_matrix,
        target_corr_df

    ) = pearson_redundancy_filter(

        X_train=X_train,
        y_train=y_train,
        threshold=CORR_THRESHOLD
    )

    print(
        f"\nPearson筛选前变量数："
        f"{len(feature_columns)}"
    )

    print(
        f"删除高相关变量数："
        f"{len(feature_columns) - len(retained_features)}"
    )

    print(
        f"Pearson筛选后变量数："
        f"{len(retained_features)}"
    )

    corr_matrix.to_csv(
        output_dir /
        "Pearson_feature_correlation_matrix.csv",
        encoding="utf-8-sig"
    )

    target_corr_df.to_csv(
        output_dir /
        "Pearson_feature_target_correlation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    dropped_df.to_csv(
        output_dir /
        "Pearson_high_corr_dropped.csv",
        index=False,
        encoding="utf-8-sig"
    )

    retained_df = pd.DataFrame(
        {
            "Feature":
                retained_features
        }
    )

    retained_df.to_csv(
        output_dir /
        "Pearson_retained_features.csv",
        index=False,
        encoding="utf-8-sig"
    )

    X_train_filtered = X_train[
        retained_features
    ].copy()

    if len(retained_features) < TOP_K:

        raise ValueError(
            f"Pearson筛选后只剩 "
            f"{len(retained_features)} 个变量，"
            f"无法选择 Top {TOP_K}。"
        )

    print("\n" + "=" * 80)

    print(
        "开始训练 Random Forest..."
    )

    print("=" * 80)

    rf = RandomForestRegressor(

        n_estimators=
        RF_N_ESTIMATORS,

        max_depth=
        RF_MAX_DEPTH,

        min_samples_split=
        RF_MIN_SAMPLES_SPLIT,

        min_samples_leaf=
        RF_MIN_SAMPLES_LEAF,

        max_features=
        RF_MAX_FEATURES,

        random_state=
        RANDOM_STATE,

        n_jobs=
        N_JOBS,

        verbose=1
    )

    rf.fit(
        X_train_filtered,
        y_train
    )

    print(
        "\nRandom Forest训练完成。"
    )
    importance_df = pd.DataFrame(
        {
            "Feature":
                retained_features,

            "Importance":
                rf.feature_importances_
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    importance_df.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(importance_df) + 1
        )
    )

    top30_df = (
        importance_df
        .head(TOP_K)
        .copy()
    )

    top30_features = (
        top30_df[
            "Feature"
        ]
        .tolist()
    )

    print("\n" + "=" * 80)
    print("最终 RF Top 30")
    print("=" * 80)

    for _, row in top30_df.iterrows():

        print(
            f"{int(row['Rank']):2d}. "
            f"{row['Feature']:<55} "
            f"{row['Importance']:.8f}"
        )

    importance_df.to_csv(
        output_dir /
        "RF_feature_importance_after_Pearson.csv",
        index=False,
        encoding="utf-8-sig"
    )

    top30_df.to_csv(
        output_dir /
        "RF_Top30_features.csv",
        index=False,
        encoding="utf-8-sig"
    )

    selected_columns = []

    if TIME_COLUMN in df.columns:

        selected_columns.append(
            TIME_COLUMN
        )

    selected_columns.extend(
        top30_features
    )

    selected_columns.append(
        TARGET_COLUMN
    )

    # Full
    final_full = df[
        selected_columns
    ].copy()

    # Train
    final_train = train_df[
        selected_columns
    ].copy()

    # Validation
    final_val = val_df[
        selected_columns
    ].copy()

    # Test
    final_test = test_df[
        selected_columns
    ].copy()


    final_full.to_csv(
        output_dir /
        "NOx_Pearson_RF_Top30_full.csv",
        index=False,
        encoding="utf-8-sig"
    )

    final_train.to_csv(
        output_dir /
        "NOx_Pearson_RF_Top30_train.csv",
        index=False,
        encoding="utf-8-sig"
    )

    final_val.to_csv(
        output_dir /
        "NOx_Pearson_RF_Top30_val.csv",
        index=False,
        encoding="utf-8-sig"
    )

    final_test.to_csv(
        output_dir /
        "NOx_Pearson_RF_Top30_test.csv",
        index=False,
        encoding="utf-8-sig"
    )


    print("\n" + "=" * 80)
    print("特征筛选完成")
    print("=" * 80)

    print(
        f"原始候选变量："
        f"{len(feature_columns)}"
    )

    print(
        f"Pearson删除："
        f"{len(feature_columns) - len(retained_features)}"
    )

    print(
        f"Pearson保留："
        f"{len(retained_features)}"
    )

    print(
        f"RF最终选择："
        f"{len(top30_features)}"
    )

    print("\n最终Top30：")

    for i, feature in enumerate(
        top30_features,
        start=1
    ):

        print(
            f"{i:2d}. {feature}"
        )

    print(
        f"\n所有结果已保存到：\n"
        f"{output_dir}"
    )


if __name__ == "__main__":

    main()