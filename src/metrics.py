import numpy as np
import pandas as pd


def newsvendor_loss(y_true, y_pred, tau=0.75, c_o=1.0):
    """Newsvendor loss: c_u * max(0, y - y_hat) + c_o * max(0, y_hat - y), tau = c_u / (c_u + c_o).
    При tau=0.75 и c_o=1 получается c_u=3: недопрогноз в 3 раза дороже перепрогноза.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=np.float64))
    c_u = c_o * tau / (1.0 - tau)
    shortage = np.maximum(0.0, y - p)
    overage = np.maximum(0.0, p - y)
    return float(np.mean(c_u * shortage + c_o * overage))


def newsvendor_per_row(y_true, y_pred, tau=0.75, c_o=1.0):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=np.float64))
    c_u = c_o * tau / (1.0 - tau)
    return c_u * np.maximum(0.0, y - p) + c_o * np.maximum(0.0, p - y)


def compute_metrics(y_true, y_pred, tau=0.75):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=np.float64))
    err = p - y
    abs_err = np.abs(err)
    sum_y = max(float(np.sum(y)), 1e-12)
    return {
        "NV_075": newsvendor_loss(y, p, tau=tau),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(abs_err)),
        "WAPE_%": 100.0 * float(np.sum(abs_err)) / sum_y,
        "WPE_%": 100.0 * float(np.sum(err)) / sum_y,
    }


def eval_segments(df_val, y_pred, top25_mask, tau=0.75):
    """Метрики на чистых днях (stock_hour6_22_cnt == 0), на чистых днях 25% рядов
    с самым частым дефицитом (маска по train) и на всех строках.
    """
    y = df_val["sale_amount"].to_numpy(dtype=np.float64)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=np.float64))
    clean = (df_val["stock_hour6_22_cnt"].to_numpy() == 0)
    clean_top = clean & np.asarray(top25_mask, dtype=bool)
    m_clean = compute_metrics(y[clean], p[clean], tau=tau)
    m_top = compute_metrics(y[clean_top], p[clean_top], tau=tau)
    m_all = compute_metrics(y, p, tau=tau)
    return {
        "NV_clean": m_clean["NV_075"],
        "RMSE_clean": m_clean["RMSE"],
        "MAE_clean": m_clean["MAE"],
        "WAPE_clean_%": m_clean["WAPE_%"],
        "WPE_clean_%": m_clean["WPE_%"],
        "NV_top25_so": m_top["NV_075"],
        "WPE_top25_so_%": m_top["WPE_%"],
        "NV_all": m_all["NV_075"],
        "WAPE_all_%": m_all["WAPE_%"],
    }


def cluster_bootstrap_nv_diff(y_true, pred_a, pred_b, cluster_ids, tau=0.75, n_boot=500, seed=42):
    """Бутстреп по магазинам для относительной разницы NV модели B и модели A, в %.
    negative value means model B has LOWER Newsvendor loss (better) than A.
    """
    loss_a = newsvendor_per_row(y_true, pred_a, tau=tau)
    loss_b = newsvendor_per_row(y_true, pred_b, tau=tau)
    df = pd.DataFrame({"c": cluster_ids, "a": loss_a, "b": loss_b})
    grp = df.groupby("c", sort=False).agg(sa=("a", "sum"), sb=("b", "sum"), n=("a", "size"))
    sa = grp["sa"].to_numpy()
    sb = grp["sb"].to_numpy()
    n_c = len(sa)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    sum_a = sa[idx].sum(axis=1)
    sum_b = sb[idx].sum(axis=1)
    rel_pct = 100.0 * (sum_b - sum_a) / np.maximum(sum_a, 1e-12)
    point = 100.0 * (sb.sum() - sa.sum()) / max(sa.sum(), 1e-12)
    lo, hi = np.percentile(rel_pct, [2.5, 97.5])
    return {
        "point_rel_%": float(point),
        "ci95_lo_%": float(lo),
        "ci95_hi_%": float(hi),
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


def compute_psi(expected, actual, bins=10):
    """Population Stability Index."""
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) == 0 or len(a) == 0:
        return np.nan
    qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0] = -np.inf
    qs[-1] = np.inf
    e_cnt = np.histogram(e, bins=qs)[0].astype(np.float64)
    a_cnt = np.histogram(a, bins=qs)[0].astype(np.float64)
    e_pct = np.clip(e_cnt / max(e_cnt.sum(), 1.0), 1e-6, 1.0)
    a_pct = np.clip(a_cnt / max(a_cnt.sum(), 1.0), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))
