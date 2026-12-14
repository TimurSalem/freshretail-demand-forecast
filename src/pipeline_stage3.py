import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from huggingface_hub import hf_hub_download
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LassoCV, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from metrics import (
    cluster_bootstrap_nv_diff,
    compute_metrics,
    compute_psi,
    eval_segments,
    newsvendor_loss,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
TAU = 0.75
SELECTED_CITIES = [4, 5, 11, 15]  # 404 190 строк, 104 магазина, 4491 ряд по 90 дней
OUT_DIR = Path(os.environ.get("STAGE3_OUT", "results"))

ID_CAT_COLS = [
    "city_id",
    "store_id",
    "product_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]


def load_slice(with_eval=False):
    # with_eval=True: eval.parquet приклеивается к train, чтобы у тестовой недели были лаги
    t0 = time.time()
    files = ["data/train.parquet"] + (["data/eval.parquet"] if with_eval else [])
    parts = []
    for f in files:
        p = hf_hub_download(repo_id="Dingdong-Inc/FreshRetailNet-50K", filename=f, repo_type="dataset")
        parts.append(pd.read_parquet(p))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["city_id"].isin(SELECTED_CITIES)].copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    # проверка окна часов и аномалий discount
    hs_mat = np.vstack(df["hours_stock_status"].to_numpy())
    hsale_mat = np.vstack(df["hours_sale"].to_numpy()).astype(np.float32)

    match_0_24 = float((hs_mat[:, 0:24].sum(axis=1) == df["stock_hour6_22_cnt"].to_numpy()).mean())
    match_6_22 = float((hs_mat[:, 6:22].sum(axis=1) == df["stock_hour6_22_cnt"].to_numpy()).mean())
    n_disc_gt1 = int((df["discount"] > 1.0).sum())
    n_disc_lt0 = int((df["discount"] < 0.0).sum())
    n_sale_lt0 = int((df["sale_amount"] < 0.0).sum())

    # discount > 1 встречается 34 раза, обрезаем до [0, 1]
    df["discount_raw_gt1"] = (df["discount"] > 1.0).astype(np.int8)
    df["discount"] = df["discount"].clip(0.0, 1.0).astype(np.float32)

    # дневные сводки по часам; в признаки идут только со сдвигом на 1 день
    instock_6_22 = (16 - df["stock_hour6_22_cnt"].to_numpy()).astype(np.float32)
    df["_instock_h"] = instock_6_22
    df["_sales_per_instock_h"] = df["sale_amount"].to_numpy(dtype=np.float32) / np.maximum(instock_6_22, 1.0)
    evening_sales = hsale_mat[:, 16:22].sum(axis=1)
    df["_evening_share"] = evening_sales / (df["sale_amount"].to_numpy(dtype=np.float32) + 1e-3)
    # первый час без товара в [6, 21], иначе 22
    so_6_22 = hs_mat[:, 6:22]
    has_so = so_6_22.any(axis=1)
    first_so = np.where(has_so, 6 + np.argmax(so_6_22, axis=1), 22).astype(np.float32)
    df["_first_so_hour"] = first_so

    # почасовые массивы для опытов с восстановлением спроса
    aux = {
        "hs_6_22": so_6_22.astype(np.int8),
        "hsale_6_22": hsale_mat[:, 6:22].astype(np.float32),
        "audit": {
            "total_rows_slice": int(len(df)),
            "cities": SELECTED_CITIES,
            "n_stores": int(df["store_id"].nunique()),
            "n_skus": int(df["product_id"].nunique()),
            "n_series": int(df.groupby(["store_id", "product_id"]).ngroups),
            "dt_min": str(df["dt"].min().date()),
            "dt_max": str(df["dt"].max().date()),
            "stockout_day_rate": float((df["stock_hour6_22_cnt"] > 0).mean()),
            "match_0_24": match_0_24,
            "match_6_22": match_6_22,
            "n_disc_gt1_fixed": n_disc_gt1,
            "n_disc_lt0": n_disc_lt0,
            "n_sale_lt0": n_sale_lt0,
        },
    }
    df = df.drop(columns=["hours_sale", "hours_stock_status"])
    print(f"[load_slice] {df.shape} in {time.time()-t0:.1f}s | match[6:22]={match_6_22:.4f} | disc>1={n_disc_gt1}")
    return df, aux


def build_causal_features(df):
    """Признаки по прошлым дням: всё, что зависит от продаж и дефицита, берётся со сдвигом >= 1."""
    t0 = time.time()
    x = df.copy()
    g_key = ["store_id", "product_id"]

    # календарь
    x["weekday"] = x["dt"].dt.dayofweek.astype(np.int8)
    x["day"] = x["dt"].dt.day.astype(np.int8)
    x["month"] = x["dt"].dt.month.astype(np.int8)
    x["is_weekend"] = (x["weekday"] >= 5).astype(np.int8)
    x["dow_sin"] = np.sin(2 * np.pi * x["weekday"] / 7.0).astype(np.float32)
    x["dow_cos"] = np.cos(2 * np.pi * x["weekday"] / 7.0).astype(np.float32)
    x["day_sin"] = np.sin(2 * np.pi * x["day"] / 31.0).astype(np.float32)
    x["day_cos"] = np.cos(2 * np.pi * x["day"] / 31.0).astype(np.float32)
    x["days_since_start"] = (x["dt"] - x["dt"].min()).dt.days.astype(np.int16)

    # лаги и скользящие статистики продаж
    gs = x.groupby(g_key, sort=False)["sale_amount"]
    for lag in [1, 2, 3, 7, 14]:
        x[f"lag_{lag}"] = gs.shift(lag).astype(np.float32)

    s1 = gs.shift(1)
    x["_s1"] = s1
    gs1 = x.groupby(g_key, sort=False)["_s1"]
    x["rolling_mean_7"] = gs1.transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)
    x["rolling_std_7"] = gs1.transform(lambda s: s.rolling(7, min_periods=3).std()).astype(np.float32)
    x["rolling_median_7"] = gs1.transform(lambda s: s.rolling(7, min_periods=3).median()).astype(np.float32)
    x["rolling_q75_7"] = gs1.transform(lambda s: s.rolling(7, min_periods=3).quantile(0.75)).astype(np.float32)
    x["rolling_max_7"] = gs1.transform(lambda s: s.rolling(7, min_periods=3).max()).astype(np.float32)
    x["rolling_mean_14"] = gs1.transform(lambda s: s.rolling(14, min_periods=5).mean()).astype(np.float32)
    x["rolling_std_14"] = gs1.transform(lambda s: s.rolling(14, min_periods=5).std()).astype(np.float32)
    x["rolling_q75_14"] = gs1.transform(lambda s: s.rolling(14, min_periods=5).quantile(0.75)).astype(np.float32)
    x["ewm_mean_7"] = gs1.transform(lambda s: s.ewm(span=7, min_periods=3).mean()).astype(np.float32)
    x["trend_7_14"] = (x["rolling_mean_7"] / (x["rolling_mean_14"] + 0.05)).astype(np.float32)
    x["ratio_lag1_roll7"] = (x["lag_1"] / (x["rolling_mean_7"] + 0.05)).astype(np.float32)
    x["same_dow_mean_2w"] = (0.5 * (x["lag_7"] + x["lag_14"])).astype(np.float32)
    x["cv_7"] = (x["rolling_std_7"] / (x["rolling_mean_7"] + 0.05)).astype(np.float32)

    # F3: история дефицита и почасового профиля
    x["_so_flag_s1"] = x.groupby(g_key, sort=False)["stock_hour6_22_cnt"].shift(1).gt(0).astype(np.float32)
    x["lag1_so_hours"] = x.groupby(g_key, sort=False)["stock_hour6_22_cnt"].shift(1).astype(np.float32)
    x["_so_h_s1"] = x["lag1_so_hours"]
    x["so_rate_7d"] = x.groupby(g_key, sort=False)["_so_flag_s1"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)
    x["so_rate_14d"] = x.groupby(g_key, sort=False)["_so_flag_s1"].transform(lambda s: s.rolling(14, min_periods=5).mean()).astype(np.float32)
    x["so_hours_mean_7d"] = x.groupby(g_key, sort=False)["_so_h_s1"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)

    x["lag1_sales_per_instock_h"] = x.groupby(g_key, sort=False)["_sales_per_instock_h"].shift(1).astype(np.float32)
    x["roll7_sales_per_instock_h"] = x.groupby(g_key, sort=False)["lag1_sales_per_instock_h"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)
    x["lag1_evening_share"] = x.groupby(g_key, sort=False)["_evening_share"].shift(1).astype(np.float32)
    x["roll7_evening_share"] = x.groupby(g_key, sort=False)["lag1_evening_share"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)
    x["lag1_first_so_hour"] = x.groupby(g_key, sort=False)["_first_so_hour"].shift(1).astype(np.float32)
    x["roll7_first_so_hour"] = x.groupby(g_key, sort=False)["lag1_first_so_hour"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)

    # F4: скидки и акции (discount и activity_flag известны утром дня dt)
    x["discount_depth"] = (1.0 - x["discount"]).astype(np.float32)
    x["discount_lag1"] = x.groupby(g_key, sort=False)["discount"].shift(1).astype(np.float32)
    x["discount_change"] = (x["discount"] - x["discount_lag1"]).astype(np.float32)
    x["discount_roll7_mean"] = x.groupby(g_key, sort=False)["discount_lag1"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)
    x["discount_vs_roll7"] = (x["discount"] - x["discount_roll7_mean"]).astype(np.float32)
    x["promo_x_weekend"] = (x["discount_depth"] * x["is_weekend"]).astype(np.float32)
    x["discount_depth_x_roll7"] = (x["discount_depth"] * x["rolling_mean_7"]).astype(np.float32)
    x["activity_lag1"] = x.groupby(g_key, sort=False)["activity_flag"].shift(1).astype(np.float32)
    x["activity_rate_7d"] = x.groupby(g_key, sort=False)["activity_lag1"].transform(lambda s: s.rolling(7, min_periods=3).mean()).astype(np.float32)

    # средние продажи категории в магазине за прошлые 7 дней
    sc_daily = (
        x.groupby(["store_id", "first_category_id", "dt"], sort=False)["sale_amount"]
        .mean()
        .reset_index()
        .sort_values(["store_id", "first_category_id", "dt"])
    )
    sc_daily["store_cat1_roll7_mean"] = (
        sc_daily.groupby(["store_id", "first_category_id"], sort=False)["sale_amount"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
        .astype(np.float32)
    )
    x = x.merge(
        sc_daily[["store_id", "first_category_id", "dt", "store_cat1_roll7_mean"]],
        on=["store_id", "first_category_id", "dt"],
        how="left",
    )
    x["sku_vs_cat_ratio"] = (x["rolling_mean_7"] / (x["store_cat1_roll7_mean"] + 0.05)).astype(np.float32)

    # отклонение температуры от средней за прошлые 7 дней
    ct_daily = (
        x.groupby(["city_id", "dt"], sort=False)["avg_temperature"]
        .mean()
        .reset_index()
        .sort_values(["city_id", "dt"])
    )
    ct_daily["temp_roll7"] = (
        ct_daily.groupby("city_id", sort=False)["avg_temperature"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
        .astype(np.float32)
    )
    x = x.merge(ct_daily[["city_id", "dt", "temp_roll7"]], on=["city_id", "dt"], how="left")
    x["temp_diff_7d"] = (x["avg_temperature"] - x["temp_roll7"]).astype(np.float32)

    x = x.drop(columns=["_s1", "_so_flag_s1", "_so_h_s1", "_instock_h", "_sales_per_instock_h", "_evening_share", "_first_so_hour", "temp_roll7"])
    print(f"[build_causal_features] {x.shape} in {time.time()-t0:.1f}s")
    return x


def add_oof_target_encoding(df_tr, df_va, m=20.0, n_blocks=5):
    """Сглаженный target encoding и частоты, обучаются только на df_tr.
    Для df_tr значения out-of-fold по n_blocks блокам дат, для df_va по всему df_tr.
    """
    tr = df_tr.copy()
    va = df_va.copy()
    global_mean = float(tr["sale_amount"].mean())
    global_q75 = float(tr["sale_amount"].quantile(0.75))

    dates = np.sort(tr["dt"].unique())
    date_to_blk = {d: int(i * n_blocks / len(dates)) for i, d in enumerate(dates)}
    blks = tr["dt"].map(date_to_blk).to_numpy()

    specs = [
        (["product_id"], "te_product"),
        (["store_id"], "te_store"),
        (["third_category_id"], "te_third_cat"),
        (["store_id", "first_category_id"], "te_store_cat1"),
    ]

    for cols, name in specs:
        oof_mean = np.full(len(tr), global_mean, dtype=np.float32)
        for b in range(n_blocks):
            in_b = (blks == b)
            fit_part = tr.loc[~in_b]
            stats = fit_part.groupby(cols)["sale_amount"].agg(["count", "mean"])
            enc = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
            mapped = tr.loc[in_b, cols].merge(enc.rename("v"), left_on=cols, right_index=True, how="left", sort=False)["v"]
            oof_mean[in_b] = mapped.fillna(global_mean).to_numpy(dtype=np.float32)
        tr[name] = oof_mean

        stats_full = tr.groupby(cols)["sale_amount"].agg(["count", "mean"])
        enc_full = (stats_full["count"] * stats_full["mean"] + m * global_mean) / (stats_full["count"] + m)
        va[name] = (
            va[cols].merge(enc_full.rename("v"), left_on=cols, right_index=True, how="left", sort=False)["v"]
            .fillna(global_mean)
            .to_numpy(dtype=np.float32)
        )

    # квантиль 0.75 продаж товара
    oof_q75 = np.full(len(tr), global_q75, dtype=np.float32)
    for b in range(n_blocks):
        in_b = (blks == b)
        fit_part = tr.loc[~in_b]
        cnt = fit_part.groupby("product_id")["sale_amount"].count()
        q75 = fit_part.groupby("product_id")["sale_amount"].quantile(0.75)
        enc = (cnt * q75 + m * global_q75) / (cnt + m)
        oof_q75[in_b] = tr.loc[in_b, "product_id"].map(enc).fillna(global_q75).to_numpy(dtype=np.float32)
    tr["te_product_q75"] = oof_q75
    cnt_f = tr.groupby("product_id")["sale_amount"].count()
    q75_f = tr.groupby("product_id")["sale_amount"].quantile(0.75)
    enc_q75 = (cnt_f * q75_f + m * global_q75) / (cnt_f + m)
    va["te_product_q75"] = va["product_id"].map(enc_q75).fillna(global_q75).to_numpy(dtype=np.float32)

    for c, fname in [("product_id", "product_freq"), ("store_id", "store_freq")]:
        vc = tr[c].value_counts() / len(tr)
        tr[fname] = tr[c].map(vc).fillna(0.0).astype(np.float32)
        va[fname] = va[c].map(vc).fillna(0.0).astype(np.float32)

    return tr, va


def get_feature_blocks():
    f0 = ID_CAT_COLS + [
        "discount", "holiday_flag", "activity_flag",
        "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
        "lag_1", "lag_7", "rolling_mean_7", "rolling_std_7",
        "weekday", "day", "month", "is_weekend",
    ]
    f1 = ["dow_sin", "dow_cos", "day_sin", "day_cos", "days_since_start"]
    f2 = [
        "lag_2", "lag_3", "lag_14",
        "rolling_median_7", "rolling_q75_7", "rolling_max_7",
        "rolling_mean_14", "rolling_std_14", "rolling_q75_14",
        "ewm_mean_7", "trend_7_14", "ratio_lag1_roll7", "same_dow_mean_2w", "cv_7",
    ]
    f3 = [
        "lag1_so_hours", "so_rate_7d", "so_rate_14d", "so_hours_mean_7d",
        "lag1_sales_per_instock_h", "roll7_sales_per_instock_h",
        "lag1_evening_share", "roll7_evening_share",
        "lag1_first_so_hour", "roll7_first_so_hour",
    ]
    f4 = [
        "discount_depth", "discount_lag1", "discount_change",
        "discount_roll7_mean", "discount_vs_roll7",
        "promo_x_weekend", "discount_depth_x_roll7",
        "activity_lag1", "activity_rate_7d",
    ]
    f5 = [
        "te_product", "te_store", "te_third_cat", "te_store_cat1", "te_product_q75",
        "product_freq", "store_freq", "store_cat1_roll7_mean", "sku_vs_cat_ratio",
        "temp_diff_7d",
    ]
    weather_cols = ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level", "temp_diff_7d"]
    return {"F0": f0, "F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5, "weather": weather_cols}


def get_top25_mask(df_tr, df_va):
    """Маска 25% рядов с самой большой долей дней с дефицитом (по df_tr)."""
    so_by_series = df_tr.groupby(["store_id", "product_id"])["stock_hour6_22_cnt"].apply(lambda s: (s > 0).mean())
    thr = float(so_by_series.quantile(0.75))
    hi_keys = set(so_by_series[so_by_series >= thr].index)
    va_keys = list(zip(df_va["store_id"].to_numpy(), df_va["product_id"].to_numpy()))
    return np.array([k in hi_keys for k in va_keys], dtype=bool), thr


def fit_lgb(tr, va, features, objective="quantile", alpha=TAU, params=None, sample_weight=None, y_col="sale_amount"):
    base = {
        "objective": objective,
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    if objective == "quantile":
        base["alpha"] = alpha
    if params:
        base.update(params)
    model = lgb.LGBMRegressor(**base)
    cat_in = [c for c in ID_CAT_COLS if c in features]
    fit_kw = {"categorical_feature": cat_in if cat_in else "auto"}
    if va is not None:
        # ранняя остановка по чистым дням валидации
        eval_clean = (va["stock_hour6_22_cnt"].to_numpy() == 0)
        fit_kw["eval_set"] = [(va.loc[eval_clean, features], va.loc[eval_clean, "sale_amount"])]
        fit_kw["callbacks"] = [lgb.early_stopping(40, verbose=False)]
    if sample_weight is not None:
        fit_kw["sample_weight"] = sample_weight
    model.fit(tr[features], tr[y_col], **fit_kw)
    if va is None:
        return model, None
    pred = np.maximum(0.0, model.predict(va[features]))
    return model, pred


def calibrate_shift_scale(y_clean, pred_clean, tau=TAU):
    """Подбор сдвига d и множителя k по NV на чистых днях."""
    res_d = minimize(lambda d: newsvendor_loss(y_clean, pred_clean + d[0], tau=tau), x0=[0.15], method="Nelder-Mead")
    res_k = minimize(lambda k: newsvendor_loss(y_clean, pred_clean * k[0], tau=tau), x0=[1.25], method="Nelder-Mead")
    return float(res_d.x[0]), float(res_k.x[0])


def compute_hourly_recovery_weights(tr_df, hs_6_22_tr, hsale_6_22_tr):
    """Доля дневного спроса W_in, которая пришлась на часы с товаром.
    Профиль спроса по часам оценивается по чистым дням train отдельно для каждой first_category_id.
    """
    clean = (tr_df["stock_hour6_22_cnt"].to_numpy() == 0)
    global_prof = hsale_6_22_tr[clean].sum(axis=0).astype(np.float64)
    global_prof = global_prof / max(global_prof.sum(), 1e-12)

    cat_vals = tr_df["first_category_id"].to_numpy()
    cat_profs = {}
    for c in np.unique(cat_vals):
        m = clean & (cat_vals == c)
        if m.sum() >= 200:
            pr = hsale_6_22_tr[m].sum(axis=0).astype(np.float64)
            s = pr.sum()
            cat_profs[int(c)] = pr / s if s > 1e-6 else global_prof
        else:
            cat_profs[int(c)] = global_prof

    W_in = np.ones(len(tr_df), dtype=np.float64)
    instock_mask = (1 - hs_6_22_tr).astype(np.float64)
    for c, pr in cat_profs.items():
        m = (cat_vals == c)
        W_in[m] = instock_mask[m] @ pr
    W_in = np.clip(W_in, 0.30, 1.0)
    return W_in


def main():
    T_START = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    df_raw, aux = load_slice()
    results["audit_stage2"] = aux["audit"]

    df_feat = build_causal_features(df_raw)
    df_feat["_orig_idx"] = np.arange(len(df_feat))
    # первые 14 дней уходят на прогрев лагов
    warmup_cutoff = df_feat["dt"].min() + pd.Timedelta(days=14)
    df_mod = df_feat[df_feat["dt"] >= warmup_cutoff].copy().reset_index(drop=True)
    print(f"Modeling rows after 14d warmup ({warmup_cutoff.date()}..{df_mod['dt'].max().date()}): {len(df_mod)}")

    # 3 фолда expanding CV и валидационная неделя (последние 7 дней train.parquet); eval.parquet не трогаем
    cv_folds = [
        ("Fold1", "2024-05-28", "2024-05-29", "2024-06-04"),
        ("Fold2", "2024-06-04", "2024-06-05", "2024-06-11"),
        ("Fold3", "2024-06-11", "2024-06-12", "2024-06-18"),
    ]
    main_tr_end, main_va_start, main_va_end = "2024-06-18", "2024-06-19", "2024-06-25"

    def slice_split(tr_end, va_start, va_end):
        tr = df_mod[df_mod["dt"] <= tr_end].copy()
        va = df_mod[(df_mod["dt"] >= va_start) & (df_mod["dt"] <= va_end)].copy()
        tr, va = add_oof_target_encoding(tr, va)
        top25, thr = get_top25_mask(tr, va)
        return tr, va, top25, thr

    print("\n=== Preparing 3 CV folds + main validation split ===")
    cv_data = []
    for name, te_d, vs_d, ve_d in cv_folds:
        tr_f, va_f, top_f, thr_f = slice_split(te_d, vs_d, ve_d)
        cv_data.append((name, tr_f, va_f, top_f))
        print(f"  {name}: train={len(tr_f)} (..{te_d}) | val={len(va_f)} ({vs_d}..{ve_d}) | clean_val={(va_f['stock_hour6_22_cnt']==0).sum()}")

    tr_main, va_main, top25_main, so_thr_main = slice_split(main_tr_end, main_va_start, main_va_end)
    clean_mask_main = (va_main["stock_hour6_22_cnt"].to_numpy() == 0)
    print(f"  MAIN:  train={len(tr_main)} (..{main_tr_end}) | val_main={len(va_main)} ({main_va_start}..{main_va_end}) | clean_val={clean_mask_main.sum()} | top25_so_thr={so_thr_main:.3f}")

    results["splits"] = {
        "eval_parquet_touched": False,
        "warmup_start": str(warmup_cutoff.date()),
        "train_main_rows": int(len(tr_main)),
        "train_main_dates": f"{tr_main['dt'].min().date()} .. {tr_main['dt'].max().date()}",
        "val_main_rows": int(len(va_main)),
        "val_main_clean_rows": int(clean_mask_main.sum()),
        "val_main_clean_top25_rows": int((clean_mask_main & top25_main).sum()),
        "val_main_dates": f"{va_main['dt'].min().date()} .. {va_main['dt'].max().date()}",
        "top25_so_threshold": so_thr_main,
        "cv_folds": [{"name": n, "train_rows": int(len(t)), "val_rows": int(len(v)), "val_clean": int((v["stock_hour6_22_cnt"]==0).sum())} for n, t, v, _ in cv_data],
    }

    blocks = get_feature_blocks()
    f_all = blocks["F0"] + blocks["F1"] + blocks["F2"] + blocks["F3"] + blocks["F4"] + blocks["F5"]

    # ============================================================
    # 1. аномалии (без stock_hour6_22_cnt в признаках)
    # ============================================================
    print("\n=== 1. W12 Anomaly Re-Check (strictly without stockout leakage) ===")
    # IQR внутри каждого ряда
    q = tr_main.groupby(["store_id", "product_id"])["sale_amount"].quantile([0.25, 0.75]).unstack()
    iqr_hi = q[0.75] + 1.5 * (q[0.75] - q[0.25])
    iqr_lo = q[0.25] - 1.5 * (q[0.75] - q[0.25])
    keys_tr = pd.MultiIndex.from_frame(tr_main[["store_id", "product_id"]])
    iqr_flag = (tr_main["sale_amount"].to_numpy() > iqr_hi.reindex(keys_tr).to_numpy()) | (
        tr_main["sale_amount"].to_numpy() < iqr_lo.reindex(keys_tr).to_numpy()
    )

    # IsolationForest
    iso_feats = ["sale_amount", "lag_1", "lag_7", "rolling_mean_7", "discount", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level", "weekday"]
    imp = SimpleImputer(strategy="median")
    X_iso = imp.fit_transform(tr_main[iso_feats])
    iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=RANDOM_STATE, n_jobs=-1)
    iso_flag = (iso.fit_predict(X_iso) == -1)

    p95_tr = float(tr_main["sale_amount"].quantile(0.95))
    p99_tr = float(tr_main["sale_amount"].quantile(0.99))
    iso_top5_removed = float(iso_flag[tr_main["sale_amount"].to_numpy() >= p95_tr].mean())
    iso_top1_removed = float(iso_flag[tr_main["sale_amount"].to_numpy() >= p99_tr].mean())
    iso_disc_removed = float(iso_flag[tr_main["discount"].to_numpy() < 0.85].mean())

    _, p_anom_all = fit_lgb(tr_main, va_main, blocks["F0"], objective="quantile", alpha=TAU)
    _, p_anom_iqr = fit_lgb(tr_main.loc[~iqr_flag], va_main, blocks["F0"], objective="quantile", alpha=TAU)
    _, p_anom_iso = fit_lgb(tr_main.loc[~iso_flag], va_main, blocks["F0"], objective="quantile", alpha=TAU)

    p95_va = float(va_main.loc[clean_mask_main, "sale_amount"].quantile(0.95))
    peak_mask = clean_mask_main & (va_main["sale_amount"].to_numpy() >= p95_va)
    promo_mask = clean_mask_main & ((va_main["discount"].to_numpy() < 0.85) | (va_main["activity_flag"].to_numpy() == 1))

    w12_rows = []
    for lbl, pred, rem_rate in [
        ("All train (keep peaks)", p_anom_all, 0.0),
        ("Drop per-SKU IQR", p_anom_iqr, float(iqr_flag.mean())),
        ("Drop IsoForest 2%", p_anom_iso, float(iso_flag.mean())),
    ]:
        m = eval_segments(va_main, pred, top25_main, tau=TAU)
        nv_peak = newsvendor_loss(va_main.loc[peak_mask, "sale_amount"], pred[peak_mask], tau=TAU)
        nv_promo = newsvendor_loss(va_main.loc[promo_mask, "sale_amount"], pred[promo_mask], tau=TAU)
        w12_rows.append({"variant": lbl, "removed_%": 100 * rem_rate, **m, "NV_promo": nv_promo, "NV_top5_peaks": nv_peak})
    results["w12_anomalies"] = {
        "iso_top1_removed_%": 100 * iso_top1_removed,
        "iso_top5_removed_%": 100 * iso_top5_removed,
        "iso_deep_discount_removed_%": 100 * iso_disc_removed,
        "table": w12_rows,
    }
    print(pd.DataFrame(w12_rows)[["variant", "removed_%", "NV_clean", "NV_promo", "NV_top5_peaks", "WAPE_clean_%"]].to_string(index=False))

    # ============================================================
    # 2. добавляем блоки признаков по одному
    # ============================================================
    print("\n=== 2. Stepwise Feature Engineering Ablation (F0 -> F5 + Weather Ablation) ===")
    fe_steps = [
        ("F0: Base (Stage 2, 22 feat)", blocks["F0"]),
        ("F0+F1: +Cyclic calendar", blocks["F0"] + blocks["F1"]),
        ("F0..F2: +Rich lags/EWMA/quantiles", blocks["F0"] + blocks["F1"] + blocks["F2"]),
        ("F0..F3: +Stockout & hourly history", blocks["F0"] + blocks["F1"] + blocks["F2"] + blocks["F3"]),
        ("F0..F4: +Promo dynamics & interactions", blocks["F0"] + blocks["F1"] + blocks["F2"] + blocks["F3"] + blocks["F4"]),
        ("F0..F5: +OOF Target Enc & category velocity", f_all),
        ("F0..F5 NO weather (ablation)", [c for c in f_all if c not in blocks["weather"]]),
    ]
    fe_table = []
    for name, cols in fe_steps:
        cv_nvs = []
        for _, tr_f, va_f, top_f in cv_data:
            _, pf = fit_lgb(tr_f, va_f, cols, objective="quantile", alpha=TAU)
            cv_nvs.append(eval_segments(va_f, pf, top_f, tau=TAU)["NV_clean"])
        _, pm = fit_lgb(tr_main, va_main, cols, objective="quantile", alpha=TAU)
        mm = eval_segments(va_main, pm, top25_main, tau=TAU)
        fe_table.append({"step": name, "n_features": len(cols), "CV3_NV_clean": float(np.mean(cv_nvs)), **mm})
    results["fe_ablation"] = fe_table
    print(pd.DataFrame(fe_table)[["step", "n_features", "CV3_NV_clean", "NV_clean", "NV_top25_so", "WAPE_clean_%"]].to_string(index=False))

    # ============================================================
    # 3. отбор признаков: критерии считаем на Fold2, вариант выбираем по Fold3
    # ============================================================
    print("\n=== 3. Feature Selection (fit on Fold2, chosen on unseen Fold3, verified on val_main) ===")
    stds = tr_main[f_all].std()
    zero_var = list(stds[stds < 1e-8].index)

    _, tr_f2, va_f2, top_f2 = cv_data[1]
    _, tr_f3, va_f3, top_f3 = cv_data[2]

    samp_mi = tr_f2.sample(n=min(35000, len(tr_f2)), random_state=RANDOM_STATE)
    X_mi = SimpleImputer(strategy="median").fit_transform(samp_mi[f_all])
    mi_scores = mutual_info_regression(X_mi, samp_mi["sale_amount"].to_numpy(), random_state=RANDOM_STATE)
    mi_map = dict(zip(f_all, [float(v) for v in mi_scores]))

    # из пары с |r| > 0.96 убираем признак с меньшей MI
    corr_mat = tr_f2[f_all].corr().abs()
    dropped_corr = []
    kept_after_corr = list(f_all)
    for i in range(len(f_all)):
        for j in range(i + 1, len(f_all)):
            ci, cj = f_all[i], f_all[j]
            if ci in kept_after_corr and cj in kept_after_corr and corr_mat.loc[ci, cj] > 0.96:
                drop_c = ci if mi_map[ci] < mi_map[cj] else cj
                kept_after_corr.remove(drop_c)
                dropped_corr.append((drop_c, ci if drop_c == cj else cj, float(corr_mat.loc[ci, cj])))

    # PSI train_main и val_main
    psi_map = {c: compute_psi(tr_main[c].to_numpy(), va_main[c].to_numpy()) for c in f_all}
    top_psi = sorted(psi_map.items(), key=lambda kv: -kv[1])[:10]

    # LassoCV на Fold2
    lasso_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lasso", LassoCV(cv=3, random_state=RANDOM_STATE, n_jobs=-1, max_iter=2000)),
    ])
    samp_lasso = tr_f2.sample(n=min(55000, len(tr_f2)), random_state=RANDOM_STATE)
    lasso_pipe.fit(samp_lasso[f_all], samp_lasso["sale_amount"].to_numpy())
    lasso_coefs = dict(zip(f_all, [float(v) for v in lasso_pipe.named_steps["lasso"].coef_]))
    lasso_zeroed = [c for c, v in lasso_coefs.items() if abs(v) < 1e-6]

    # gain и permutation importance на Fold2
    m_f2, _ = fit_lgb(tr_f2, va_f2, f_all, objective="quantile", alpha=TAU)
    gain_imp = dict(zip(f_all, [float(v) for v in m_f2.booster_.feature_importance(importance_type="gain")]))

    f2_clean = (va_f2["stock_hour6_22_cnt"].to_numpy() == 0)
    X_f2_c = va_f2.loc[f2_clean, f_all].copy()
    y_f2_c = va_f2.loc[f2_clean, "sale_amount"].to_numpy(dtype=np.float64)
    base_nv_f2 = newsvendor_loss(y_f2_c, m_f2.predict(X_f2_c), tau=TAU)

    rng = np.random.default_rng(RANDOM_STATE)
    perm_imp = {}
    for c in f_all:
        deltas = []
        orig_col = X_f2_c[c].to_numpy().copy()
        for _ in range(3):
            X_f2_c[c] = rng.permutation(orig_col)
            deltas.append(newsvendor_loss(y_f2_c, m_f2.predict(X_f2_c), tau=TAU) - base_nv_f2)
        X_f2_c[c] = orig_col
        perm_imp[c] = float(np.mean(deltas))

    # permutation importance по группам признаков
    groups = {
        "IDs & Categories": ID_CAT_COLS,
        "Sales Lags & Rolling (F0+F2)": ["lag_1", "lag_7", "rolling_mean_7", "rolling_std_7"] + blocks["F2"],
        "Stockout & Hourly History (F3)": blocks["F3"],
        "Promo & Discounts (F4)": ["discount", "activity_flag"] + blocks["F4"],
        "Calendar & Cyclic (F0+F1)": ["holiday_flag", "weekday", "day", "month", "is_weekend"] + blocks["F1"],
        "OOF Target Enc & Cat Velocity (F5)": [c for c in blocks["F5"] if c != "temp_diff_7d"],
        "Weather": blocks["weather"],
    }
    group_perm = {}
    for gname, gcols in groups.items():
        deltas = []
        saved = {c: X_f2_c[c].to_numpy().copy() for c in gcols}
        for _ in range(5):
            perm_idx = rng.permutation(len(X_f2_c))
            for c in gcols:
                X_f2_c[c] = saved[c][perm_idx]
            deltas.append(newsvendor_loss(y_f2_c, m_f2.predict(X_f2_c), tau=TAU) - base_nv_f2)
        for c in gcols:
            X_f2_c[c] = saved[c]
        group_perm[gname] = float(np.mean(deltas))

    f_perm_pos = [c for c in f_all if perm_imp[c] > 0.0]
    f_perm_top45 = [c for c, _ in sorted(perm_imp.items(), key=lambda kv: -kv[1])[:45]]
    f_hybrid = [c for c in kept_after_corr if perm_imp[c] > -1e-4]

    fs_candidates = [
        ("All F5 features", f_all),
        ("Filter: Corr |r|<=0.96", kept_after_corr),
        ("Perm > 0 (Fold2)", f_perm_pos),
        ("Perm Top-45 (Fold2)", f_perm_top45),
        ("Hybrid (Corr + Perm>-1e-4)", f_hybrid),
    ]
    fs_table = []
    for name, cols in fs_candidates:
        _, pf3 = fit_lgb(tr_f3, va_f3, cols, objective="quantile", alpha=TAU)
        f3_nv = eval_segments(va_f3, pf3, top_f3, tau=TAU)["NV_clean"]
        _, pm = fit_lgb(tr_main, va_main, cols, objective="quantile", alpha=TAU)
        mm = eval_segments(va_main, pm, top25_main, tau=TAU)
        fs_table.append({"strategy": name, "n_features": len(cols), "Unseen_Fold3_NV": float(f3_nv), **mm})

    # лучший набор по NV на Fold3
    best_fs_row = min(fs_table, key=lambda r: (round(r["Unseen_Fold3_NV"], 5), r["n_features"]))
    best_fs_name = best_fs_row["strategy"]
    SELECTED_FEATURES = dict(fs_candidates)[best_fs_name]
    print(f"Selected feature set (on unseen Fold3): {best_fs_name} ({len(SELECTED_FEATURES)} features)")
    print(pd.DataFrame(fs_table)[["strategy", "n_features", "Unseen_Fold3_NV", "NV_clean", "NV_top25_so", "WAPE_clean_%"]].to_string(index=False))

    results["feature_selection"] = {
        "zero_var": zero_var,
        "dropped_corr": dropped_corr,
        "lasso_zeroed_count": len(lasso_zeroed),
        "lasso_zeroed": lasso_zeroed,
        "top_psi_features": top_psi,
        "group_permutation_fold2": sorted(group_perm.items(), key=lambda kv: -kv[1]),
        "top20_perm_fold2": sorted(perm_imp.items(), key=lambda kv: -kv[1])[:20],
        "bottom10_perm_fold2": sorted(perm_imp.items(), key=lambda kv: kv[1])[:10],
        "top15_gain_fold2": sorted(gain_imp.items(), key=lambda kv: -kv[1])[:15],
        "top15_mi_fold2": sorted(mi_map.items(), key=lambda kv: -kv[1])[:15],
        "comparison": fs_table,
        "chosen_strategy": best_fs_name,
        "selected_features": SELECTED_FEATURES,
    }

    # ============================================================
    # 4. обработка дней с дефицитом в обучении
    # ============================================================
    print("\n=== 4. Stockout Treatment Experiments in Train (Quantile 0.75 & MSE) ===")
    hs_tr_idx = tr_main["_orig_idx"].to_numpy()
    W_in_main = compute_hourly_recovery_weights(tr_main, aux["hs_6_22"][hs_tr_idx], aux["hsale_6_22"][hs_tr_idx])
    so_cnt_tr = tr_main["stock_hour6_22_cnt"].to_numpy()
    y_raw_tr = tr_main["sale_amount"].to_numpy(dtype=np.float64)
    y_rec_full = np.where(so_cnt_tr > 0, np.minimum(y_raw_tr / W_in_main, 3.0 * np.maximum(y_raw_tr, 0.1)), y_raw_tr)
    y_rec_a25 = y_raw_tr + 0.25 * (y_rec_full - y_raw_tr)
    y_rec_a50 = y_raw_tr + 0.50 * (y_rec_full - y_raw_tr)
    w_avail = (16.0 - so_cnt_tr) / 16.0
    w_avail = np.clip(w_avail, 0.15, 1.0)
    w_clean_up = np.where(so_cnt_tr == 0, 1.0, 0.30)

    tr_so_work = tr_main.copy()
    tr_so_work["y_rec_full"] = y_rec_full.astype(np.float32)
    tr_so_work["y_rec_a25"] = y_rec_a25.astype(np.float32)
    tr_so_work["y_rec_a50"] = y_rec_a50.astype(np.float32)

    so_experiments = [
        ("S0: Raw all train (Quantile 0.75)", tr_so_work, "sale_amount", "quantile", None),
        ("S1: Drop ALL stockout days (so==0, Quantile 0.75)", tr_so_work[so_cnt_tr == 0], "sale_amount", "quantile", None),
        ("S2: Soft filter (so<=4h, Quantile 0.75)", tr_so_work[so_cnt_tr <= 4], "sale_amount", "quantile", None),
        ("S3: Naive recovery y/W_in (Quantile 0.75)", tr_so_work, "y_rec_full", "quantile", None),
        ("S4a: Shrinkage recovery alpha=0.25 (Quantile 0.75)", tr_so_work, "y_rec_a25", "quantile", None),
        ("S4b: Shrinkage recovery alpha=0.50 (Quantile 0.75)", tr_so_work, "y_rec_a50", "quantile", None),
        ("S5a: Sample weight (16-so)/16 (Quantile 0.75)", tr_so_work, "sale_amount", "quantile", w_avail),
        ("S5b: Sample weight clean=1 / so=0.3 (Quantile 0.75)", tr_so_work, "sale_amount", "quantile", w_clean_up),
        ("S0-MSE: Raw all train (MSE)", tr_so_work, "sale_amount", "regression", None),
        ("S3-MSE: Naive recovery y/W_in (MSE)", tr_so_work, "y_rec_full", "regression", None),
    ]
    so_table = []
    for name, df_t, ycol, obj, sw in so_experiments:
        _, pm = fit_lgb(df_t, va_main, SELECTED_FEATURES, objective=obj, alpha=TAU, sample_weight=sw, y_col=ycol)
        mm = eval_segments(va_main, pm, top25_main, tau=TAU)
        so_table.append({"treatment": name, "train_rows": int(len(df_t)), **mm})
    results["stockout_treatments"] = so_table
    print(pd.DataFrame(so_table)[["treatment", "train_rows", "NV_clean", "NV_top25_so", "RMSE_clean", "WPE_clean_%"]].to_string(index=False))

    # вариант выбираем по Fold3, а не по val_main
    f3_hs_idx = tr_f3["_orig_idx"].to_numpy()
    W_in_f3 = compute_hourly_recovery_weights(tr_f3, aux["hs_6_22"][f3_hs_idx], aux["hsale_6_22"][f3_hs_idx])
    so_f3 = tr_f3["stock_hour6_22_cnt"].to_numpy()
    y_f3_raw = tr_f3["sale_amount"].to_numpy(dtype=np.float64)
    y_f3_rec = np.where(so_f3 > 0, np.minimum(y_f3_raw / W_in_f3, 3.0 * np.maximum(y_f3_raw, 0.1)), y_f3_raw)
    tr_f3_so = tr_f3.copy()
    tr_f3_so["y_rec_a25"] = (y_f3_raw + 0.25 * (y_f3_rec - y_f3_raw)).astype(np.float32)
    f3_so_checks = {
        "S0_raw": (tr_f3_so, "sale_amount", None),
        "S1_drop_so": (tr_f3_so[so_f3 == 0], "sale_amount", None),
        "S2_soft_le4": (tr_f3_so[so_f3 <= 4], "sale_amount", None),
        "S4a_shrink25": (tr_f3_so, "y_rec_a25", None),
        "S5a_w_avail": (tr_f3_so, "sale_amount", np.clip((16.0 - so_f3) / 16.0, 0.15, 1.0)),
        "S5b_w_clean": (tr_f3_so, "sale_amount", np.where(so_f3 == 0, 1.0, 0.30)),
    }
    f3_so_scores = {}
    for k, (dft, yc, sw) in f3_so_checks.items():
        _, pf = fit_lgb(dft, va_f3, SELECTED_FEATURES, objective="quantile", alpha=TAU, sample_weight=sw, y_col=yc)
        f3_so_scores[k] = eval_segments(va_f3, pf, top_f3, tau=TAU)["NV_clean"]
    best_so_key = min(f3_so_scores, key=f3_so_scores.get)
    results["stockout_cv_choice"] = {"fold3_scores": f3_so_scores, "chosen": best_so_key}
    print("Stockout strategy chosen on Fold3 CV:", best_so_key, f3_so_scores)

    def apply_so_policy(df_in, key):
        so_c = df_in["stock_hour6_22_cnt"].to_numpy()
        if key == "S0_raw":
            return df_in, "sale_amount", None
        if key == "S1_drop_so":
            return df_in[so_c == 0], "sale_amount", None
        if key == "S2_soft_le4":
            return df_in[so_c <= 4], "sale_amount", None
        if key == "S4a_shrink25":
            idx_i = df_in["_orig_idx"].to_numpy()
            W_i = compute_hourly_recovery_weights(df_in, aux["hs_6_22"][idx_i], aux["hsale_6_22"][idx_i])
            yr = df_in["sale_amount"].to_numpy(dtype=np.float64)
            yrec = np.where(so_c > 0, np.minimum(yr / W_i, 3.0 * np.maximum(yr, 0.1)), yr)
            out = df_in.copy()
            out["y_rec_a25"] = (yr + 0.25 * (yrec - yr)).astype(np.float32)
            return out, "y_rec_a25", None
        if key == "S5a_w_avail":
            return df_in, "sale_amount", np.clip((16.0 - so_c) / 16.0, 0.15, 1.0)
        if key == "S5b_w_clean":
            return df_in, "sale_amount", np.where(so_c == 0, 1.0, 0.30)
        return df_in, "sale_amount", None

    # ============================================================
    # 5. сравнение моделей разных классов
    # ============================================================
    print("\n=== 5. Comparing 4+ Model Classes on val_main ===")
    model_rows = []
    val_preds = {}

    def record_model(family, name, pred, notes=""):
        mm = eval_segments(va_main, pred, top25_main, tau=TAU)
        model_rows.append({"family": family, "model": name, **mm, "notes": notes})
        val_preds[name] = np.maximum(0.0, np.asarray(pred, dtype=np.float64))
        print(f"  [{family:10s}] {name:38s} | NV={mm['NV_clean']:.4f} | Top25={mm['NV_top25_so']:.4f} | RMSE={mm['RMSE_clean']:.4f} | WAPE={mm['WAPE_clean_%']:.2f}% | WPE={mm['WPE_clean_%']:+.2f}%")

    # бейзлайны без ML
    record_model("Baseline", "Naive lag_7", va_main["lag_7"].to_numpy(), "Same weekday last week")
    record_model("Baseline", "Rolling mean 7d (B0)", va_main["rolling_mean_7"].to_numpy(), "Simple 7d moving avg")
    record_model("Baseline", "Rolling median 7d", va_main["rolling_median_7"].to_numpy(), "Simple 7d median")
    # множитель k для скользящего среднего подбираем на Fold3
    f3_c_mask = (va_f3["stock_hour6_22_cnt"].to_numpy() == 0)
    _, k_b0 = calibrate_shift_scale(va_f3.loc[f3_c_mask, "sale_amount"].to_numpy(), va_f3.loc[f3_c_mask, "rolling_mean_7"].to_numpy(), tau=TAU)
    record_model("Baseline", f"Rolling mean 7d * k* ({k_b0:.2f})", va_main["rolling_mean_7"].to_numpy() * k_b0, "Strong non-ML heuristic")
    record_model("Baseline", "Rolling Q75 14d (non-ML)", va_main["rolling_q75_14"].to_numpy(), "Non-ML empirical quantile")

    # линейные модели (без сырых ID)
    lin_feats = [c for c in SELECTED_FEATURES if c not in ID_CAT_COLS]
    for lname, est in [
        ("Ridge (alpha=10)", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
        ("HuberRegressor", HuberRegressor(max_iter=300, alpha=1.0)),
        ("LassoCV (L1)", LassoCV(cv=3, random_state=RANDOM_STATE, n_jobs=-1)),
    ]:
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", est)])
        # сдвиг и множитель для Ridge подбираем на Fold3
        if lname.startswith("Ridge"):
            pipe.fit(tr_f3[lin_feats], tr_f3["sale_amount"])
            p_f3_r = np.maximum(0.0, pipe.predict(va_f3[lin_feats]))
            d_r, k_r = calibrate_shift_scale(va_f3.loc[f3_c_mask, "sale_amount"].to_numpy(), p_f3_r[f3_c_mask], tau=TAU)
        pipe.fit(tr_main[lin_feats], tr_main["sale_amount"])
        pm = np.maximum(0.0, pipe.predict(va_main[lin_feats]))
        record_model("Linear", lname, pm, f"{len(lin_feats)} numeric/TE features")
        if lname.startswith("Ridge"):
            record_model("Linear", f"Ridge + shift ({d_r:+.2f})", pm + d_r, "Post-calibrated additive")
            record_model("Linear", f"Ridge * scale ({k_r:.2f})", pm * k_r, "Post-calibrated multiplicative")

    # бэггинг
    imp_tree = SimpleImputer(strategy="median")
    X_tr_imp = imp_tree.fit_transform(tr_main[SELECTED_FEATURES]).astype(np.float32)
    X_va_imp = imp_tree.transform(va_main[SELECTED_FEATURES]).astype(np.float32)
    y_tr_np = tr_main["sale_amount"].to_numpy(dtype=np.float32)

    rf = RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=30, max_features=0.7, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_tr_imp, y_tr_np)
    p_rf = rf.predict(X_va_imp)
    record_model("Bagging", "RandomForest (MSE)", p_rf, "100 trees, depth=14")

    et = ExtraTreesRegressor(n_estimators=100, max_depth=16, min_samples_leaf=25, max_features=0.7, random_state=RANDOM_STATE, n_jobs=-1)
    et.fit(X_tr_imp, y_tr_np)
    p_et = et.predict(X_va_imp)
    record_model("Bagging", "ExtraTrees (MSE)", p_et, "100 trees, depth=16")

    # бустинги: LightGBM
    _, p_lgb_mse_f3 = fit_lgb(tr_f3, va_f3, SELECTED_FEATURES, objective="regression")
    d_lgb, k_lgb = calibrate_shift_scale(va_f3.loc[f3_c_mask, "sale_amount"].to_numpy(), p_lgb_mse_f3[f3_c_mask], tau=TAU)

    _, p_lgb_mse = fit_lgb(tr_main, va_main, SELECTED_FEATURES, objective="regression")
    record_model("GBDT", "LightGBM (MSE, raw)", p_lgb_mse, "Standard L2 loss")
    record_model("GBDT", f"LightGBM (MSE + shift {d_lgb:+.2f})", p_lgb_mse + d_lgb, "L2 + additive calibration")
    record_model("GBDT", f"LightGBM (MSE * scale {k_lgb:.2f})", p_lgb_mse * k_lgb, "L2 + multiplicative calibration")

    _, p_lgb_mae = fit_lgb(tr_main, va_main, SELECTED_FEATURES, objective="regression_l1")
    record_model("GBDT", "LightGBM (MAE / L1)", p_lgb_mae, "Median objective")

    _, p_lgb_q_raw = fit_lgb(tr_main, va_main, SELECTED_FEATURES, objective="quantile", alpha=TAU)
    record_model("GBDT", "LightGBM (Quantile 0.75, default)", p_lgb_q_raw, "Default GBDT quantile")

    tr_best_so, ycol_so, sw_so = apply_so_policy(tr_main, best_so_key)
    _, p_lgb_q_so = fit_lgb(tr_best_so, va_main, SELECTED_FEATURES, objective="quantile", alpha=TAU, sample_weight=sw_so, y_col=ycol_so)
    record_model("GBDT", f"LightGBM (Quantile 0.75, {best_so_key})", p_lgb_q_so, f"With CV-chosen stockout policy")

    # CatBoost
    cat_cols_sel = [c for c in ID_CAT_COLS if c in SELECTED_FEATURES]
    cb_tr = tr_best_so[SELECTED_FEATURES].copy()
    cb_va = va_main[SELECTED_FEATURES].copy()
    for c in cat_cols_sel:
        cb_tr[c] = cb_tr[c].astype(int)
        cb_va[c] = cb_va[c].astype(int)

    cb_rmse = CatBoostRegressor(
        loss_function="RMSE", iterations=700, learning_rate=0.06, depth=6,
        l2_leaf_reg=5.0, random_seed=RANDOM_STATE, thread_count=-1, verbose=0,
    )
    cb_rmse.fit(tr_main[SELECTED_FEATURES].assign(**{c: tr_main[c].astype(int) for c in cat_cols_sel}), tr_main["sale_amount"],
                cat_features=cat_cols_sel, eval_set=(cb_va.loc[clean_mask_main], va_main.loc[clean_mask_main, "sale_amount"]),
                early_stopping_rounds=40, verbose=False)
    record_model("GBDT", "CatBoost (RMSE)", cb_rmse.predict(cb_va), "Native categoricals")

    cb_q = CatBoostRegressor(
        loss_function=f"Quantile:alpha={TAU}", iterations=800, learning_rate=0.06, depth=6,
        l2_leaf_reg=5.0, random_seed=RANDOM_STATE, thread_count=-1, verbose=0,
    )
    cb_q.fit(cb_tr, tr_best_so[ycol_so], sample_weight=sw_so, cat_features=cat_cols_sel,
             eval_set=(cb_va.loc[clean_mask_main], va_main.loc[clean_mask_main, "sale_amount"]),
             early_stopping_rounds=50, verbose=False)
    record_model("GBDT", f"CatBoost (Quantile 0.75, default)", cb_q.predict(cb_va), f"Native cats + {best_so_key}")

    # XGBoost, категории фиксируем по train
    def fit_xgb_cats(df_tr):
        return {c: np.sort(df_tr[c].dropna().unique()) for c in cat_cols_sel}

    def to_xgb_df(df_in, cat_map):
        out = df_in[SELECTED_FEATURES].copy()
        for c in cat_cols_sel:
            out[c] = pd.Categorical(out[c], categories=cat_map[c])
        return out

    cats_all = fit_xgb_cats(tr_main)
    cats_so = fit_xgb_cats(tr_best_so)
    xgb_tr_all = to_xgb_df(tr_main, cats_all)
    xgb_va_all = to_xgb_df(va_main, cats_all)
    xgb_tr_so = to_xgb_df(tr_best_so, cats_so)
    xgb_va = to_xgb_df(va_main, cats_so)

    xgb_mse = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=600, learning_rate=0.05, max_depth=6,
        min_child_weight=30, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        random_state=RANDOM_STATE, n_jobs=-1, early_stopping_rounds=40,
    )
    xgb_mse.fit(xgb_tr_all, tr_main["sale_amount"],
                eval_set=[(xgb_va_all.loc[clean_mask_main], va_main.loc[clean_mask_main, "sale_amount"])],
                verbose=False)
    record_model("GBDT", "XGBoost (MSE)", xgb_mse.predict(xgb_va_all), "hist + native cats")

    xgb_q = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=TAU, n_estimators=700, learning_rate=0.05, max_depth=6,
        min_child_weight=30, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        random_state=RANDOM_STATE, n_jobs=-1, early_stopping_rounds=40,
    )
    xgb_q.fit(xgb_tr_so, tr_best_so[ycol_so], sample_weight=sw_so,
              eval_set=[(xgb_va.loc[clean_mask_main], va_main.loc[clean_mask_main, "sale_amount"])],
              verbose=False)
    record_model("GBDT", "XGBoost (Quantile 0.75, default)", xgb_q.predict(xgb_va), f"hist + native cats + {best_so_key}")

    # ============================================================
    # 6. Optuna на expanding CV (val_main не используется)
    # ============================================================
    print("\n=== 6. Optuna Hyperparameter Tuning on Expanding CV ===")
    cv_so_prepared = []
    for name, tr_f, va_f, top_f in cv_data:
        dft, yc, sw = apply_so_policy(tr_f, best_so_key)
        cv_so_prepared.append((name, dft, yc, sw, va_f, top_f))

    # LightGBM, 16 попыток
    lgb_trials_log = []
    def obj_lgb(trial):
        params = {
            "n_estimators": 800,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.09, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 24, 110),
            "max_depth": trial.suggest_int("max_depth", 5, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 25, 150),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        scores = []
        for _, dft, yc, sw, vaf, topf in cv_so_prepared:
            _, pf = fit_lgb(dft, vaf, SELECTED_FEATURES, objective="quantile", alpha=TAU, params=params, sample_weight=sw, y_col=yc)
            scores.append(eval_segments(vaf, pf, topf, tau=TAU)["NV_clean"])
        mean_sc = float(np.mean(scores))
        lgb_trials_log.append({"trial": trial.number, "cv3_nv": mean_sc, **params})
        return mean_sc

    study_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_lgb.optimize(obj_lgb, n_trials=16, show_progress_bar=False)
    best_lgb_params = {**study_lgb.best_params, "n_estimators": 1200}
    print(f"  Optuna LightGBM best CV3 NV={study_lgb.best_value:.5f} | params={study_lgb.best_params}")

    m_lgb_tuned, p_lgb_tuned = fit_lgb(tr_best_so, va_main, SELECTED_FEATURES, objective="quantile", alpha=TAU, params=best_lgb_params, sample_weight=sw_so, y_col=ycol_so)
    record_model("GBDT-Tuned", "LightGBM (Quantile 0.75, Optuna)", p_lgb_tuned, f"best_iter={m_lgb_tuned.best_iteration_}")

    # XGBoost, 12 попыток
    xgb_trials_log = []
    xgb_cv_cache = []
    for _, dft, yc, sw, vaf, topf in cv_so_prepared:
        cm = fit_xgb_cats(dft)
        xgb_cv_cache.append((to_xgb_df(dft, cm), dft[yc], sw, to_xgb_df(vaf, cm), vaf, topf, (vaf["stock_hour6_22_cnt"].to_numpy() == 0)))
    def obj_xgb(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 20, 120),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
        }
        scores = []
        for Xt, yt, sw, Xv, vaf, topf, ec in xgb_cv_cache:
            m = xgb.XGBRegressor(
                objective="reg:quantileerror", quantile_alpha=TAU, n_estimators=700,
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
                random_state=RANDOM_STATE, n_jobs=-1, early_stopping_rounds=35, **params,
            )
            m.fit(Xt, yt, sample_weight=sw, eval_set=[(Xv.loc[ec], vaf.loc[ec, "sale_amount"])], verbose=False)
            pf = np.maximum(0.0, m.predict(Xv))
            scores.append(eval_segments(vaf, pf, topf, tau=TAU)["NV_clean"])
        mean_sc = float(np.mean(scores))
        xgb_trials_log.append({"trial": trial.number, "cv3_nv": mean_sc, **params})
        return mean_sc

    study_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 1))
    study_xgb.optimize(obj_xgb, n_trials=12, show_progress_bar=False)
    best_xgb_params = study_xgb.best_params
    print(f"  Optuna XGBoost  best CV3 NV={study_xgb.best_value:.5f} | params={best_xgb_params}")

    m_xgb_tuned = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=TAU, n_estimators=1200,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        random_state=RANDOM_STATE, n_jobs=-1, early_stopping_rounds=45, **best_xgb_params,
    )
    m_xgb_tuned.fit(xgb_tr_so, tr_best_so[ycol_so], sample_weight=sw_so,
                    eval_set=[(xgb_va.loc[clean_mask_main], va_main.loc[clean_mask_main, "sale_amount"])],
                    verbose=False)
    p_xgb_tuned = np.maximum(0.0, m_xgb_tuned.predict(xgb_va))
    record_model("GBDT-Tuned", "XGBoost (Quantile 0.75, Optuna)", p_xgb_tuned, f"best_iter={m_xgb_tuned.best_iteration}")

    # CatBoost, 6 попыток на Fold2 и Fold3
    cb_trials_log = []
    cb_cv_cache = []
    for _, dft, yc, sw, vaf, topf in cv_so_prepared[1:]:
        ec = (vaf["stock_hour6_22_cnt"].to_numpy() == 0)
        Xt = dft[SELECTED_FEATURES].copy()
        Xv = vaf[SELECTED_FEATURES].copy()
        for c in cat_cols_sel:
            Xt[c] = Xt[c].astype(int)
            Xv[c] = Xv[c].astype(int)
        cb_cv_cache.append((Xt, dft[yc], sw, Xv, vaf, topf, ec))

    def obj_cb(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.12, log=True),
            "depth": trial.suggest_int("depth", 5, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 2.5),
        }
        scores = []
        for Xt, yt, sw, Xv, vaf, topf, ec in cb_cv_cache:
            m = CatBoostRegressor(
                loss_function=f"Quantile:alpha={TAU}", iterations=500,
                random_seed=RANDOM_STATE, thread_count=-1, verbose=0, **params,
            )
            m.fit(Xt, yt, sample_weight=sw, cat_features=cat_cols_sel,
                  eval_set=(Xv.loc[ec], vaf.loc[ec, "sale_amount"]), early_stopping_rounds=35, verbose=False)
            pf = np.maximum(0.0, m.predict(Xv))
            scores.append(eval_segments(vaf, pf, topf, tau=TAU)["NV_clean"])
        mean_sc = float(np.mean(scores))
        cb_trials_log.append({"trial": trial.number, "cv2_nv": mean_sc, **params})
        return mean_sc

    study_cb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 2))
    study_cb.optimize(obj_cb, n_trials=6, show_progress_bar=False)
    best_cb_params = study_cb.best_params
    print(f"  Optuna CatBoost best CV2 NV={study_cb.best_value:.5f} | params={best_cb_params}")

    m_cb_tuned = CatBoostRegressor(
        loss_function=f"Quantile:alpha={TAU}", iterations=1000,
        random_seed=RANDOM_STATE, thread_count=-1, verbose=0, **best_cb_params,
    )
    m_cb_tuned.fit(cb_tr, tr_best_so[ycol_so], sample_weight=sw_so, cat_features=cat_cols_sel,
                   eval_set=(cb_va.loc[clean_mask_main], va_main.loc[clean_mask_main, "sale_amount"]),
                   early_stopping_rounds=50, verbose=False)
    p_cb_tuned = np.maximum(0.0, m_cb_tuned.predict(cb_va))
    record_model("GBDT-Tuned", "CatBoost (Quantile 0.75, Optuna)", p_cb_tuned, f"best_iter={m_cb_tuned.get_best_iteration()}")

    # ============================================================
    # 7. бленд, веса подбираем по OOF прогнозам трёх фолдов
    # ============================================================
    print("\n=== 7. OOF Blending (weights learned on 3-Fold CV, tested on val_main) ===")
    oof_y, oof_lgb, oof_xgb, oof_cb = [], [], [], []
    for (Xt_x, yt_x, sw_x, Xv_x, vaf, _, ec), (_, dft, yc, sw, _, _) in zip(xgb_cv_cache, cv_so_prepared):
        oof_y.append(vaf.loc[ec, "sale_amount"].to_numpy(dtype=np.float64))
        _, pl = fit_lgb(dft, vaf, SELECTED_FEATURES, objective="quantile", alpha=TAU, params=best_lgb_params, sample_weight=sw, y_col=yc)
        oof_lgb.append(pl[ec])

        mx = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=TAU, n_estimators=900,
                              tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
                              random_state=RANDOM_STATE, n_jobs=-1, early_stopping_rounds=40, **best_xgb_params)
        mx.fit(Xt_x, yt_x, sample_weight=sw_x, eval_set=[(Xv_x.loc[ec], vaf.loc[ec, "sale_amount"])], verbose=False)
        oof_xgb.append(np.maximum(0.0, mx.predict(Xv_x.loc[ec])))

        Xt_c = dft[SELECTED_FEATURES].copy()
        Xv_c = vaf.loc[ec, SELECTED_FEATURES].copy()
        for c in cat_cols_sel:
            Xt_c[c] = Xt_c[c].astype(int)
            Xv_c[c] = Xv_c[c].astype(int)
        mc = CatBoostRegressor(loss_function=f"Quantile:alpha={TAU}", iterations=800,
                               random_seed=RANDOM_STATE, thread_count=-1, verbose=0, **best_cb_params)
        mc.fit(Xt_c, dft[yc], sample_weight=sw, cat_features=cat_cols_sel,
               eval_set=(Xv_c, vaf.loc[ec, "sale_amount"]), early_stopping_rounds=40, verbose=False)
        oof_cb.append(np.maximum(0.0, mc.predict(Xv_c)))

    oof_y = np.concatenate(oof_y)
    oof_lgb = np.concatenate(oof_lgb)
    oof_xgb = np.concatenate(oof_xgb)
    oof_cb = np.concatenate(oof_cb)

    # корреляция ошибок
    err_df = pd.DataFrame({
        "LightGBM": oof_lgb - oof_y,
        "XGBoost": oof_xgb - oof_y,
        "CatBoost": oof_cb - oof_y,
    })
    err_corr = err_df.corr().to_dict()

    def blend_obj(raw_w):
        w = np.exp(raw_w)
        w = w / w.sum()
        p = w[0] * oof_lgb + w[1] * oof_xgb + w[2] * oof_cb
        return newsvendor_loss(oof_y, p, tau=TAU)

    res_w = minimize(blend_obj, x0=[0.0, 0.0, 0.0], method="Nelder-Mead")
    w_opt = np.exp(res_w.x)
    w_opt = (w_opt / w_opt.sum()).tolist()
    print(f"  Optimal OOF blend weights (LGB/XGB/CB): {[round(x, 3) for x in w_opt]}")

    p_blend = w_opt[0] * p_lgb_tuned + w_opt[1] * p_xgb_tuned + w_opt[2] * p_cb_tuned
    record_model("Ensemble", "Blend (LGB + XGB + CB, OOF weights)", p_blend, f"w={[round(x, 2) for x in w_opt]}")

    p_blend2 = 0.5 * p_lgb_tuned + 0.5 * p_cb_tuned
    record_model("Ensemble", "Equal Blend (50% LGB + 50% CB)", p_blend2, "Simple equal weights")

    # ============================================================
    # 8. бутстреп, кривая обучения, чувствительность к tau
    # ============================================================
    print("\n=== 8. Bootstrap CIs, Learning Curve & Tau Sensitivity ===")
    y_vc = va_main.loc[clean_mask_main, "sale_amount"].to_numpy(dtype=np.float64)
    st_vc = va_main.loc[clean_mask_main, "store_id"].to_numpy()
    top_vc = top25_main[clean_mask_main]

    tuned_candidates = [
        ("LightGBM (Quantile 0.75, Optuna)", p_lgb_tuned),
        ("XGBoost (Quantile 0.75, Optuna)", p_xgb_tuned),
        ("CatBoost (Quantile 0.75, Optuna)", p_cb_tuned),
    ]
    best_single_name, best_single_pred = min(tuned_candidates, key=lambda kv: newsvendor_loss(y_vc, kv[1][clean_mask_main], tau=TAU))
    best_overall_name, best_overall_pred = (
        ("Blend (LGB + XGB + CB, OOF weights)", p_blend)
        if newsvendor_loss(y_vc, p_blend[clean_mask_main], tau=TAU) < newsvendor_loss(y_vc, best_single_pred[clean_mask_main], tau=TAU)
        else (best_single_name, best_single_pred)
    )

    bootstraps = {
        "best_vs_B0_roll7": cluster_bootstrap_nv_diff(y_vc, val_preds["Rolling mean 7d (B0)"][clean_mask_main], best_overall_pred[clean_mask_main], st_vc, tau=TAU),
        "best_vs_B0_calibrated": cluster_bootstrap_nv_diff(y_vc, val_preds[f"Rolling mean 7d * k* ({k_b0:.2f})"][clean_mask_main], best_overall_pred[clean_mask_main], st_vc, tau=TAU),
        "best_vs_lgb_mse_raw": cluster_bootstrap_nv_diff(y_vc, p_lgb_mse[clean_mask_main], best_overall_pred[clean_mask_main], st_vc, tau=TAU),
        "best_vs_lgb_mse_shift": cluster_bootstrap_nv_diff(y_vc, (p_lgb_mse + d_lgb)[clean_mask_main], best_overall_pred[clean_mask_main], st_vc, tau=TAU),
        "best_vs_lgb_mse_scale": cluster_bootstrap_nv_diff(y_vc, (p_lgb_mse * k_lgb)[clean_mask_main], best_overall_pred[clean_mask_main], st_vc, tau=TAU),
        "tuned_lgb_vs_default_lgb": cluster_bootstrap_nv_diff(y_vc, p_lgb_q_raw[clean_mask_main], p_lgb_tuned[clean_mask_main], st_vc, tau=TAU),
        "blend_vs_best_single": cluster_bootstrap_nv_diff(y_vc, best_single_pred[clean_mask_main], p_blend[clean_mask_main], st_vc, tau=TAU),
        "best_vs_B0_top25_so": cluster_bootstrap_nv_diff(y_vc[top_vc], val_preds["Rolling mean 7d (B0)"][clean_mask_main][top_vc], best_overall_pred[clean_mask_main][top_vc], st_vc[top_vc], tau=TAU),
    }
    for k, v in bootstraps.items():
        print(f"  Boot {k:28s}: {v['point_rel_%']:+.2f}%  95% CI [{v['ci95_lo_%']:+.2f}%, {v['ci95_hi_%']:+.2f}%] sig={v['significant']}")

    # кривая обучения: последние 20..100% дней train
    lc_rows = []
    unique_dates = np.sort(tr_best_so["dt"].unique())
    for frac in [0.20, 0.40, 0.60, 0.80, 1.00]:
        n_days = max(14, int(round(len(unique_dates) * frac)))
        cut_d = unique_dates[-n_days]
        sub_mask = (tr_best_so["dt"] >= cut_d).to_numpy()
        sw_sub = sw_so[sub_mask] if sw_so is not None else None
        _, p_lc = fit_lgb(tr_best_so.loc[sub_mask], va_main, SELECTED_FEATURES, objective="quantile", alpha=TAU, params=best_lgb_params, sample_weight=sw_sub, y_col=ycol_so)
        mm_lc = eval_segments(va_main, p_lc, top25_main, tau=TAU)
        lc_rows.append({"train_frac": frac, "train_days": n_days, "train_rows": int(sub_mask.sum()), "NV_clean": mm_lc["NV_clean"], "WAPE_clean_%": mm_lc["WAPE_clean_%"]})

    tau_rows = []
    for t_val in [0.60, 0.70, 0.75, 0.80, 0.85]:
        _, p_qt = fit_lgb(tr_best_so, va_main, SELECTED_FEATURES, objective="quantile", alpha=t_val, params=best_lgb_params, sample_weight=sw_so, y_col=ycol_so)
        d_t, k_t = calibrate_shift_scale(va_f3.loc[f3_c_mask, "sale_amount"].to_numpy(), p_lgb_mse_f3[f3_c_mask], tau=t_val)
        nv_b0 = newsvendor_loss(y_vc, val_preds["Rolling mean 7d (B0)"][clean_mask_main], tau=t_val)
        nv_mse = newsvendor_loss(y_vc, p_lgb_mse[clean_mask_main], tau=t_val)
        nv_mse_sh = newsvendor_loss(y_vc, (p_lgb_mse + d_t)[clean_mask_main], tau=t_val)
        nv_q = newsvendor_loss(y_vc, p_qt[clean_mask_main], tau=t_val)
        tau_rows.append({
            "tau": t_val,
            "cost_ratio_cu_co": round(t_val / (1 - t_val), 2),
            "NV_B0": nv_b0,
            "NV_LGB_MSE": nv_mse,
            "NV_LGB_MSE_shift": nv_mse_sh,
            "NV_LGB_Quantile": nv_q,
            "gain_vs_B0_%": 100.0 * (nv_q - nv_b0) / nv_b0,
            "gain_vs_MSE_shift_%": 100.0 * (nv_q - nv_mse_sh) / nv_mse_sh,
        })
    print(pd.DataFrame(tau_rows).to_string(index=False))

    lgb_eval_hist = [float(v) for v in next(iter(m_lgb_tuned.evals_result_["valid_0"].values()))]
    cb_eval_hist = [float(v) for v in next(iter(m_cb_tuned.get_evals_result()["validation"].values()))]

    results["models"] = model_rows
    results["optuna"] = {
        "lgb_best_cv3_nv": float(study_lgb.best_value),
        "lgb_best_params": best_lgb_params,
        "xgb_best_cv3_nv": float(study_xgb.best_value),
        "xgb_best_params": best_xgb_params,
        "cb_best_cv3_nv": float(study_cb.best_value),
        "cb_best_params": best_cb_params,
    }
    results["ensemble"] = {
        "oof_weights_lgb_xgb_cb": w_opt,
        "oof_error_corr": err_corr,
        "best_single_model": best_single_name,
        "best_overall_model": best_overall_name,
    }
    results["bootstraps"] = bootstraps
    results["learning_curve"] = lc_rows
    results["tau_sensitivity"] = tau_rows
    results["convergence"] = {
        "lgb_best_iter": int(m_lgb_tuned.best_iteration_),
        "lgb_val_loss_curve": lgb_eval_hist[::10],
        "cb_best_iter": int(m_cb_tuned.get_best_iteration()),
        "cb_val_loss_curve": cb_eval_hist[::10],
    }
    results["runtime_sec"] = float(time.time() - T_START)

    with open(OUT_DIR / "stage3_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "selected_cities": SELECTED_CITIES,
            "selected_features": SELECTED_FEATURES,
            "stockout_policy": best_so_key,
            "lgb_params": best_lgb_params,
            "xgb_params": best_xgb_params,
            "cb_params": best_cb_params,
            "blend_weights_lgb_xgb_cb": w_opt,
        }, f, ensure_ascii=False, indent=2)
    pd.DataFrame(model_rows).to_csv(OUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(lgb_trials_log).to_csv(OUT_DIR / "optuna_lgb_trials.csv", index=False)
    pd.DataFrame(xgb_trials_log).to_csv(OUT_DIR / "optuna_xgb_trials.csv", index=False)
    pd.DataFrame(cb_trials_log).to_csv(OUT_DIR / "optuna_cb_trials.csv", index=False)

    print(f"\nALL STAGE 3 EXPERIMENTS FINISHED in {results['runtime_sec']:.1f}s!")
    print(f"Winner overall: {best_overall_name} | Best single: {best_single_name}")


if __name__ == "__main__":
    main()
