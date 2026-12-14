import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize

from metrics import cluster_bootstrap_nv_diff, eval_segments, newsvendor_loss
from pipeline_stage3 import (
    ID_CAT_COLS, RANDOM_STATE, TAU,
    add_oof_target_encoding, build_causal_features, calibrate_shift_scale,
    fit_lgb, get_top25_mask, load_slice,
)

t0 = time.time()
bp = json.loads(Path("results/best_params.json").read_text())
res = json.loads(Path("results/stage3_results.json").read_text())

FEATURES = bp["selected_features"]
cat_cols_sel = [c for c in ID_CAT_COLS if c in FEATURES]
best_lgb_p = bp["lgb_params"]
best_cb_p = bp["cb_params"]

df_raw, _ = load_slice()
df_feat = build_causal_features(df_raw)
warmup_cutoff = df_feat["dt"].min() + pd.Timedelta(days=14)
df_mod = df_feat[df_feat["dt"] >= warmup_cutoff].copy().reset_index(drop=True)

def make_split(tr_end, va_start, va_end):
    tr = df_mod[df_mod["dt"] <= tr_end].copy()
    va = df_mod[(df_mod["dt"] >= va_start) & (df_mod["dt"] <= va_end)].copy()
    tr, va = add_oof_target_encoding(tr, va)
    top25, _ = get_top25_mask(tr, va)
    return tr, va, top25

cv_specs = [
    ("Fold1", "2024-05-28", "2024-05-29", "2024-06-04"),
    ("Fold2", "2024-06-04", "2024-06-05", "2024-06-11"),
    ("Fold3", "2024-06-11", "2024-06-12", "2024-06-18"),
]
cv_data = [(n, *make_split(te, vs, ve)) for n, te, vs, ve in cv_specs]
tr_main, va_main, top25_main = make_split("2024-06-18", "2024-06-19", "2024-06-25")
clean_m = (va_main["stock_hour6_22_cnt"].to_numpy() == 0)

# OOF прогнозы на чистых днях трёх фолдов для пяти компонент:
# LGB Q75 и CB Q75 (без дней дефицита), LGB MSE (все дни и без дефицита), CB RMSE (все дни)
oof_y, oof_lq, oof_cq, oof_lm_all, oof_lm_s1, oof_cm_all = [], [], [], [], [], []
for n, tr_f, va_f, _ in cv_data:
    ec = (va_f["stock_hour6_22_cnt"].to_numpy() == 0)
    tr_s1 = tr_f[tr_f["stock_hour6_22_cnt"] == 0]
    oof_y.append(va_f.loc[ec, "sale_amount"].to_numpy(dtype=np.float64))

    _, p_lq = fit_lgb(tr_s1, va_f, FEATURES, objective="quantile", alpha=TAU, params=best_lgb_p)
    oof_lq.append(p_lq[ec])

    Xt_s1 = tr_s1[FEATURES].assign(**{c: tr_s1[c].astype(int) for c in cat_cols_sel})
    Xv_c = va_f.loc[ec, FEATURES].assign(**{c: va_f.loc[ec, c].astype(int) for c in cat_cols_sel})
    mc = CatBoostRegressor(loss_function=f"Quantile:alpha={TAU}", iterations=900, random_seed=RANDOM_STATE, thread_count=-1, verbose=0, **best_cb_p)
    mc.fit(Xt_s1, tr_s1["sale_amount"], cat_features=cat_cols_sel, eval_set=(Xv_c, va_f.loc[ec, "sale_amount"]), early_stopping_rounds=45, verbose=False)
    oof_cq.append(np.maximum(0.0, mc.predict(Xv_c)))

    _, p_lm_a = fit_lgb(tr_f, va_f, FEATURES, objective="regression")
    oof_lm_all.append(p_lm_a[ec])

    _, p_lm_1 = fit_lgb(tr_s1, va_f, FEATURES, objective="regression")
    oof_lm_s1.append(p_lm_1[ec])

    Xt_all = tr_f[FEATURES].assign(**{c: tr_f[c].astype(int) for c in cat_cols_sel})
    mc_r = CatBoostRegressor(loss_function="RMSE", iterations=700, learning_rate=0.06, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, thread_count=-1, verbose=0)
    mc_r.fit(Xt_all, tr_f["sale_amount"], cat_features=cat_cols_sel, eval_set=(Xv_c, va_f.loc[ec, "sale_amount"]), early_stopping_rounds=40, verbose=False)
    oof_cm_all.append(np.maximum(0.0, mc_r.predict(Xv_c)))

oof_y = np.concatenate(oof_y)
oof_lq = np.concatenate(oof_lq)
oof_cq = np.concatenate(oof_cq)
oof_lm_all = np.concatenate(oof_lm_all)
oof_lm_s1 = np.concatenate(oof_lm_s1)
oof_cm_all = np.concatenate(oof_cm_all)

# множители k для MSE-моделей по OOF
_, k_lm_all = calibrate_shift_scale(oof_y, oof_lm_all, tau=TAU)
_, k_lm_s1 = calibrate_shift_scale(oof_y, oof_lm_s1, tau=TAU)
_, k_cm_all = calibrate_shift_scale(oof_y, oof_cm_all, tau=TAU)
print(f"OOF-calibrated k*: LGB_MSE_all={k_lm_all:.4f}, LGB_MSE_s1={k_lm_s1:.4f}, CB_RMSE_all={k_cm_all:.4f}")

# веса бленда по OOF
M_oof = np.vstack([oof_lq, oof_cq, oof_lm_all * k_lm_all, oof_lm_s1 * k_lm_s1, oof_cm_all * k_cm_all])
names_h = ["LGB_Q75", "CB_Q75", "LGB_MSE_all*k", "LGB_MSE_s1*k", "CB_RMSE_all*k"]
for nm, row in zip(names_h, M_oof):
    print(f"  OOF {nm:15s}: NV={newsvendor_loss(oof_y, row, tau=TAU):.5f}")

def obj_h(raw_w):
    w = np.exp(raw_w); w /= w.sum()
    return newsvendor_loss(oof_y, w @ M_oof, tau=TAU)

rw = minimize(obj_h, x0=np.zeros(5), method="Nelder-Mead", options={"maxiter": 1000})
wh = np.exp(rw.x); wh = (wh / wh.sum())
print("Optimal OOF Hybrid weights:", {n: round(float(w), 3) for n, w in zip(names_h, wh)}, f"OOF NV={newsvendor_loss(oof_y, wh @ M_oof, tau=TAU):.5f}")

# проверка на val_main
tr_s1_m = tr_main[tr_main["stock_hour6_22_cnt"] == 0]
_, p_lq_m = fit_lgb(tr_s1_m, va_main, FEATURES, objective="quantile", alpha=TAU, params=best_lgb_p)

Xt_s1_m = tr_s1_m[FEATURES].assign(**{c: tr_s1_m[c].astype(int) for c in cat_cols_sel})
Xv_m = va_main[FEATURES].assign(**{c: va_main[c].astype(int) for c in cat_cols_sel})
mc_m = CatBoostRegressor(loss_function=f"Quantile:alpha={TAU}", iterations=1000, random_seed=RANDOM_STATE, thread_count=-1, verbose=0, **best_cb_p)
mc_m.fit(Xt_s1_m, tr_s1_m["sale_amount"], cat_features=cat_cols_sel, eval_set=(Xv_m.loc[clean_m], va_main.loc[clean_m, "sale_amount"]), early_stopping_rounds=50, verbose=False)
p_cq_m = np.maximum(0.0, mc_m.predict(Xv_m))

_, p_lm_a_m = fit_lgb(tr_main, va_main, FEATURES, objective="regression")
_, p_lm_1_m = fit_lgb(tr_s1_m, va_main, FEATURES, objective="regression")

Xt_all_m = tr_main[FEATURES].assign(**{c: tr_main[c].astype(int) for c in cat_cols_sel})
mc_r_m = CatBoostRegressor(loss_function="RMSE", iterations=700, learning_rate=0.06, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, thread_count=-1, verbose=0)
mc_r_m.fit(Xt_all_m, tr_main["sale_amount"], cat_features=cat_cols_sel, eval_set=(Xv_m.loc[clean_m], va_main.loc[clean_m, "sale_amount"]), early_stopping_rounds=40, verbose=False)
p_cm_a_m = np.maximum(0.0, mc_r_m.predict(Xv_m))

p_hybrid = wh[0]*p_lq_m + wh[1]*p_cq_m + wh[2]*(p_lm_a_m*k_lm_all) + wh[3]*(p_lm_1_m*k_lm_s1) + wh[4]*(p_cm_a_m*k_cm_all)
p_qblend = bp["blend_weights_lgb_xgb_cb"][0]*p_lq_m + bp["blend_weights_lgb_xgb_cb"][2]*p_cq_m

cands = [
    ("LightGBM (MSE * k_oof, all train)", p_lm_a_m * k_lm_all),
    ("LightGBM (MSE * k_oof, S1_drop_so)", p_lm_1_m * k_lm_s1),
    ("CatBoost (RMSE * k_oof, all train)", p_cm_a_m * k_cm_all),
    ("Quantile Blend (LGB + CB)", p_qblend),
    ("Hybrid OOF Blend (Quantile + Scaled MSE)", p_hybrid),
]
print("\n=== val_main results ===")
y_vc = va_main.loc[clean_m, "sale_amount"].to_numpy(dtype=np.float64)
st_vc = va_main.loc[clean_m, "store_id"].to_numpy()
top_vc = top25_main[clean_m]
hyb_summary = []
for nm, pr in cands:
    mm = eval_segments(va_main, pr, top25_main, tau=TAU)
    hyb_summary.append({"model": nm, **mm})
    print(f"  {nm:42s} | NV={mm['NV_clean']:.4f} | Top25={mm['NV_top25_so']:.4f} | RMSE={mm['RMSE_clean']:.4f} | WAPE={mm['WAPE_clean_%']:.2f}% | WPE={mm['WPE_clean_%']:+.2f}%")

b_hyb_vs_qb = cluster_bootstrap_nv_diff(y_vc, p_qblend[clean_m], p_hybrid[clean_m], st_vc, tau=TAU)
b_hyb_vs_ms = cluster_bootstrap_nv_diff(y_vc, (p_lm_a_m * k_lm_all)[clean_m], p_hybrid[clean_m], st_vc, tau=TAU)
b_hyb_vs_b0 = cluster_bootstrap_nv_diff(y_vc, va_main.loc[clean_m, "rolling_mean_7"].to_numpy(), p_hybrid[clean_m], st_vc, tau=TAU)
b_hyb_vs_b0_top = cluster_bootstrap_nv_diff(y_vc[top_vc], va_main.loc[clean_m, "rolling_mean_7"].to_numpy()[top_vc], p_hybrid[clean_m][top_vc], st_vc[top_vc], tau=TAU)
print("Boot Hybrid vs Quantile Blend:", b_hyb_vs_qb)
print("Boot Hybrid vs LGB MSE*k_oof: ", b_hyb_vs_ms)
print("Boot Hybrid vs B0 (ALL):      ", b_hyb_vs_b0)
print("Boot Hybrid vs B0 (TOP-25%):  ", b_hyb_vs_b0_top)

res["hybrid_experiment"] = {
    "oof_k_multipliers": {"lgb_mse_all": k_lm_all, "lgb_mse_s1": k_lm_s1, "cb_rmse_all": k_cm_all},
    "oof_hybrid_weights": {n: float(w) for n, w in zip(names_h, wh)},
    "val_main_table": hyb_summary,
    "bootstraps": {
        "hybrid_vs_qblend": b_hyb_vs_qb,
        "hybrid_vs_lgb_mse_scale": b_hyb_vs_ms,
        "hybrid_vs_B0": b_hyb_vs_b0,
        "hybrid_vs_B0_top25": b_hyb_vs_b0_top,
    },
}
Path("results/stage3_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
bp["hybrid_k_multipliers"] = {"lgb_mse_all": k_lm_all, "lgb_mse_s1": k_lm_s1, "cb_rmse_all": k_cm_all}
bp["hybrid_oof_weights"] = {n: float(w) for n, w in zip(names_h, wh)}
Path("results/best_params.json").write_text(json.dumps(bp, ensure_ascii=False, indent=2))
print(f"Done in {time.time()-t0:.1f}s")
