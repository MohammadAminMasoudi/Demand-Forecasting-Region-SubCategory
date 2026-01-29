import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import holidays
import lightgbm as lgb

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf

import pmdarima as pm
from prophet import Prophet


EPS = 1e-9


def fa_reshape(text: str) -> str:
    """
    Optional Persian/Arabic shaping for plot titles.
    If optional packages are not installed, returns the input as-is.
    """
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        reshaped = arabic_reshaper.reshape(str(text))
        return get_display(reshaped)
    except Exception:
        return str(text)


# ==========================================
# Metrics
# ==========================================
def compute_fa_fb(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_denom: float = 1.0,
    atol_zero: float = 1e-6,
    eps: float = EPS,
) -> Tuple[float, float, float]:
    """
    denom = sum(|y_true|)
    FA_raw = 1 - sum(|y_true - y_pred|) / denom
    FB     = sum(y_true - y_pred) / denom

    FA is clipped to [0, 1].

    If denom < min_denom:
      - if predictions are ~0 => FA=1, FB=0
      - else => NaN (undefined)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.size == 0:
        return np.nan, np.nan, np.nan

    denom = float(np.sum(np.abs(y_true)))
    if denom < min_denom:
        if np.all(np.abs(y_pred) <= atol_zero):
            return 1.0, 0.0, 1.0
        return np.nan, np.nan, np.nan

    denom = denom + eps
    err = float(np.sum(np.abs(y_true - y_pred)))
    fa_raw = 1.0 - err / denom
    fb = float(np.sum(y_true - y_pred) / denom)
    fa = float(max(0.0, min(1.0, fa_raw)))
    return fa, fb, float(fa_raw)


def compute_point_fa_fb(y_true: float, y_pred: float) -> Tuple[float, float]:
    fa, fb, _ = compute_fa_fb(np.array([y_true]), np.array([y_pred]))
    return fa, fb


def final_fa_fb_calculation(
    results_long: pd.DataFrame,
    model_cols: List[str],
    group_cols: List[str] = ["Region", "Product_Sub_Category"],
    date_col: str = "date",
    actual_col: str = "actual",
) -> pd.DataFrame:
    """
    Final FA/FB calculation (time-wise → subcategory-wise → national):

      1) For each (Region, SubCategory, date): compute 1-step FA/FB for each model
      2) For each (Region, SubCategory): average FA/FB across dates
      3) National: average those per-subcategory averages

    Returns one row per model with Final_FA/Final_FB.
    """
    df = results_long.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    rows = []
    for (region, subcat, dt), g in df.groupby(group_cols + [date_col]):
        y_true = float(g[actual_col].iloc[0])
        for m in model_cols:
            y_pred = float(g[m].iloc[0])
            fa, fb = compute_point_fa_fb(y_true, y_pred)
            rows.append(
                {
                    "Region": region,
                    "Product_Sub_Category": subcat,
                    "date": dt,
                    "model": m,
                    "FA": fa,
                    "FB": fb,
                }
            )

    per_step = pd.DataFrame(rows)

    per_series = (
        per_step.dropna(subset=["FA", "FB"])
        .groupby(["Region", "Product_Sub_Category", "model"], as_index=False)
        .agg(FA=("FA", "mean"), FB=("FB", "mean"), Num_steps=("FA", "size"))
    )

    summary = (
        per_series.groupby("model", as_index=False)
        .agg(
            Final_FA=("FA", "mean"),
            Final_FB=("FB", "mean"),
            Num_series_used=("FA", "size"),
        )
        .sort_values("Final_FA", ascending=False)
        .reset_index(drop=True)
    )

    total_series = df.groupby(group_cols).ngroups
    summary["Num_series_total"] = total_series
    summary.rename(columns={"model": "Model"}, inplace=True)
    return summary


# ==========================================
# Data prep
# ==========================================
@dataclass
class DataConfig:
    data_path: str
    date_col: str = "BillingDate"
    qty_col: str = "BillingNetQuantity"
    region_col: str = "Region"
    subcat_col: str = "Product_Sub_Category"


def load_and_aggregate_daily(cfg: DataConfig) -> pd.DataFrame:
    """
    Load raw data and aggregate to daily demand at Region × Product_Sub_Category.
    Fills missing dates with 0 for each series.
    """
    if not os.path.exists(cfg.data_path):
        raise FileNotFoundError(f"Data file not found: {cfg.data_path}")

    if cfg.data_path.lower().endswith((".xlsx", ".xls")):
        df_raw = pd.read_excel(cfg.data_path)
    else:
        df_raw = pd.read_csv(cfg.data_path)

    needed = {cfg.region_col, cfg.subcat_col, cfg.date_col, cfg.qty_col}
    missing = needed - set(df_raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df_raw[[cfg.region_col, cfg.subcat_col, cfg.date_col, cfg.qty_col]].copy()
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors="coerce")
    df = df.dropna(subset=[cfg.date_col])

    daily = (
        df.groupby([cfg.region_col, cfg.subcat_col, cfg.date_col], as_index=False)[cfg.qty_col]
        .sum()
        .rename(columns={cfg.date_col: "date", cfg.qty_col: "qty_net"})
    )
    daily["qty_net"] = daily["qty_net"].clip(lower=0)

    min_date = daily["date"].min()
    max_date = daily["date"].max()
    idx = pd.date_range(min_date, max_date, freq="D")

    full_list = []
    for (region, subcat), g in daily.groupby([cfg.region_col, cfg.subcat_col]):
        g = g.set_index("date").reindex(idx)
        g.index.name = "date"
        g = g.reset_index()
        g[cfg.region_col] = region
        g[cfg.subcat_col] = subcat
        g["qty_net"] = g["qty_net"].fillna(0)
        full_list.append(g)

    full_daily = pd.concat(full_list, ignore_index=True)
    full_daily.rename(columns={cfg.region_col: "Region", cfg.subcat_col: "Product_Sub_Category"}, inplace=True)
    return full_daily[["Region", "Product_Sub_Category", "date", "qty_net"]].copy()


def _iqr_caps(train_s: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    if train_s.nunique() <= 1:
        return None, None
    q1 = train_s.quantile(0.25)
    q3 = train_s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return None, None
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def detect_spikes_train_only(
    df: pd.DataFrame,
    train_end: pd.Timestamp,
    window: int = 21,
    z_thresh: float = 4.0,
    min_points: int = 30,
    min_mad: float = 1.0,
    eps: float = 1e-9,
) -> pd.DataFrame:
    """
    Robust train-only spike flagging and correction per series.
    Spikes are replaced by rolling median (train segment only). Adds `is_spike`.
    """
    def _process(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("date").copy()
        g["is_spike"] = 0

        mask = g["date"] <= train_end
        s = g.loc[mask, "qty_net"].astype(float)
        if s.notna().sum() < min_points:
            return g

        med = s.rolling(window, center=True, min_periods=window // 2).median()
        resid = s - med
        mad = float(np.median(np.abs(resid.dropna())))
        if np.isnan(mad) or mad < min_mad:
            return g

        z = 0.6745 * np.abs(resid) / (mad + eps)
        spike_idx = s.index[z > z_thresh]
        g.loc[spike_idx, "is_spike"] = 1
        g.loc[spike_idx, "qty_net"] = med.loc[spike_idx]
        return g

    return (
        df.groupby(["Region", "Product_Sub_Category"], group_keys=False)
        .apply(_process)
        .reset_index(drop=True)
    )


def add_outlier_caps_and_spikes(
    full_daily: pd.DataFrame,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
) -> pd.DataFrame:
    """
    Train-only IQR bounds; apply capping only up to val_end. Spike correction only in train.
    """
    df = full_daily.sort_values(["Region", "Product_Sub_Category", "date"]).copy()

    caps = (
        df[df["date"] <= train_end]
        .groupby(["Region", "Product_Sub_Category"])["qty_net"]
        .apply(_iqr_caps)
        .reset_index(name="caps")
    )
    caps["low"] = caps["caps"].apply(lambda x: x[0])
    caps["high"] = caps["caps"].apply(lambda x: x[1])
    caps = caps.drop(columns=["caps"])

    df = df.merge(caps, on=["Region", "Product_Sub_Category"], how="left")

    cap_mask = (df["date"] <= val_end) & df["low"].notna() & df["high"].notna()
    df.loc[cap_mask, "qty_net"] = df.loc[cap_mask, "qty_net"].clip(df.loc[cap_mask, "low"], df.loc[cap_mask, "high"])
    df = df.drop(columns=["low", "high"])

    df = detect_spikes_train_only(df, train_end=train_end)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dow"] = out["date"].dt.weekday
    out["week"] = out["date"].dt.isocalendar().week.astype(int)
    out["month"] = out["date"].dt.month

    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12)
    return out


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    years = list(range(out["date"].min().year, out["date"].max().year + 1))
    ir_holidays = holidays.country_holidays("IR", years=years)
    holiday_dates = pd.to_datetime(list(ir_holidays.keys()))
    holiday_set = set(holiday_dates)

    out["is_holiday"] = out["date"].isin(holiday_set).astype(int)

    cal = pd.DataFrame({"date": pd.to_datetime(sorted(out["date"].unique()))})
    cal["is_holiday"] = cal["date"].isin(holiday_set).astype(int)
    cal["pre_holiday"] = cal["date"].shift(-1).isin(holiday_set).astype(int)
    cal["post_holiday"] = cal["date"].shift(1).isin(holiday_set).astype(int)

    out = out.merge(cal[["date", "pre_holiday", "post_holiday"]], on="date", how="left")
    out[["pre_holiday", "post_holiday"]] = out[["pre_holiday", "post_holiday"]].fillna(0).astype(int)
    return out


def add_lag_rolling_features(df: pd.DataFrame, smooth_window: int = 7) -> pd.DataFrame:
    out = df.sort_values(["Region", "Product_Sub_Category", "date"]).copy()

    out["qty_smooth"] = (
        out.groupby(["Region", "Product_Sub_Category"])["qty_net"]
        .transform(lambda x: x.rolling(smooth_window, min_periods=1).median())
    )

    def _add(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("date").copy()
        g["lag_1"] = g["qty_smooth"].shift(1)
        g["lag_7"] = g["qty_smooth"].shift(7)
        g["lag_14"] = g["qty_smooth"].shift(14)
        g["roll_mean_7"] = g["qty_smooth"].shift(1).rolling(7).mean()
        g["roll_std_7"] = g["qty_smooth"].shift(1).rolling(7).std(ddof=0)
        return g

    out = out.groupby(["Region", "Product_Sub_Category"], group_keys=False).apply(_add)
    return out.reset_index(drop=True)


# ==========================================
# Classical models
# ==========================================
def naive_forecast(series: pd.Series, horizon: int) -> np.ndarray:
    last_value = float(series.iloc[-1])
    return np.round(np.repeat(last_value, horizon))


def seasonal_naive_forecast(series: pd.Series, horizon: int, seasonal_period: int = 7) -> np.ndarray:
    if len(series) < seasonal_period:
        return naive_forecast(series, horizon)
    last_season = series.iloc[-seasonal_period:]
    reps = int(np.ceil(horizon / seasonal_period))
    fc = np.tile(last_season.values, reps)[:horizon]
    return np.round(fc)


def estimate_seasonal_period(
    series: pd.Series,
    min_period: int = 2,
    max_period: int = 60,
    default: int = 7,
    acf_threshold: float = 0.3,
) -> int:
    s = pd.Series(series).astype(float)
    if len(s) < 2 * min_period:
        return default
    nlags = min(max_period, len(s) - 1)
    if nlags < min_period:
        return default
    acf_vals = acf(s, nlags=nlags, fft=True)
    lags = np.arange(1, nlags + 1)
    vals = acf_vals[1:]
    mask = lags >= min_period
    candidate_lags = lags[mask]
    candidate_vals = vals[mask]
    if len(candidate_lags) == 0:
        return default
    idx = int(np.argmax(candidate_vals))
    best_lag = int(candidate_lags[idx])
    best_val = float(candidate_vals[idx])
    return best_lag if best_val >= acf_threshold else default


def holt_winters_additive(series: pd.Series, horizon: int, seasonal_period: int) -> np.ndarray:
    if len(series) < 2 * seasonal_period:
        return np.clip(naive_forecast(series, horizon), 0, None)
    try:
        model = ExponentialSmoothing(
            series.astype(float),
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_period,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)
        fc = fit.forecast(horizon)
        fc = np.array(fc, dtype=float)
    except Exception:
        fc = np.array(naive_forecast(series, horizon), dtype=float)
    return np.round(np.clip(fc, 0, None))


def arima_auto_forecast(series: pd.Series, horizon: int, seasonal: bool = False, m: int = 1) -> np.ndarray:
    s = pd.Series(series).astype(float)
    model = pm.auto_arima(
        s,
        seasonal=seasonal,
        m=m,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
        trace=False,
    )
    fc = model.predict(n_periods=horizon)
    fc = np.array(fc, dtype=float)
    return np.round(np.clip(fc, 0, None))


def moving_average_forecast(series: pd.Series, horizon: int, window: int = 7) -> np.ndarray:
    s = pd.Series(series).astype(float)
    w = min(window, len(s))
    avg = float(s.iloc[-w:].mean())
    return np.round(np.clip(np.full(horizon, avg), 0, None))


def make_iran_holidays_for_prophet(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    years = range(start_date.year, end_date.year + 1)
    ir_h = holidays.Iran(years=years)
    rows = []
    for dt, name in ir_h.items():
        ts = pd.Timestamp(dt)
        if start_date <= ts <= end_date:
            rows.append({"ds": ts, "holiday": str(name), "lower_window": 0, "upper_window": 0})
    return pd.DataFrame(rows)


def prophet_forecast(train_dates: pd.Series, y: pd.Series, horizon: int, holidays_df: pd.DataFrame) -> np.ndarray:
    df_p = pd.DataFrame({"ds": pd.to_datetime(train_dates), "y": y.astype(float)})
    m = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        daily_seasonality=False,
        holidays=holidays_df,
    )
    m.fit(df_p)
    future = m.make_future_dataframe(periods=horizon, freq="D")
    forecast = m.predict(future)
    fc = forecast["yhat"].iloc[-horizon:].values.astype(float)
    return np.round(np.clip(fc, 0, None))


def run_classical_models(
    full_daily_base: pd.DataFrame,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    horizon: int,
) -> pd.DataFrame:
    df = full_daily_base.sort_values(["Region", "Product_Sub_Category", "date"]).copy()
    holidays_df = make_iran_holidays_for_prophet(df["date"].min(), df["date"].max() + pd.Timedelta(days=horizon))

    rows = []
    for (region, subcat), g in df.groupby(["Region", "Product_Sub_Category"]):
        g = g.sort_values("date").copy()

        train = g[g["date"] < test_start]["qty_net"].astype(float)
        test = g[(g["date"] >= test_start) & (g["date"] <= test_end)][["date", "qty_net"]].copy()

        if len(test) != horizon or len(train) < 2:
            continue

        seasonal_period = estimate_seasonal_period(train, default=7)

        fc_naive = naive_forecast(train, horizon)
        fc_seas = seasonal_naive_forecast(train, horizon, seasonal_period=seasonal_period)
        fc_hw = holt_winters_additive(train, horizon, seasonal_period=seasonal_period)

        try:
            fc_arima = arima_auto_forecast(train, horizon, seasonal=False, m=1)
        except Exception:
            fc_arima = fc_naive

        try:
            fc_sarima = arima_auto_forecast(train, horizon, seasonal=True, m=seasonal_period)
        except Exception:
            fc_sarima = fc_naive

        try:
            train_dates = g[g["date"] < test_start]["date"]
            fc_prophet = prophet_forecast(train_dates, train, horizon, holidays_df=holidays_df)
        except Exception:
            fc_prophet = fc_naive

        fc_mavg = moving_average_forecast(train, horizon, window=seasonal_period)

        out = pd.DataFrame(
            {
                "Region": region,
                "Product_Sub_Category": subcat,
                "date": test["date"].values,
                "actual": test["qty_net"].values,
                "naive": fc_naive,
                "seasonal_naive": fc_seas,
                "hw_add": fc_hw,
                "arima": fc_arima,
                "sarima": fc_sarima,
                "prophet": fc_prophet,
                "moving_avg": fc_mavg,
            }
        )
        rows.append(out)

    if not rows:
        return pd.DataFrame(
            columns=[
                "Region",
                "Product_Sub_Category",
                "date",
                "actual",
                "naive",
                "seasonal_naive",
                "hw_add",
                "arima",
                "sarima",
                "prophet",
                "moving_avg",
            ]
        )
    return pd.concat(rows, ignore_index=True)


# ==========================================
# LightGBM model
# ==========================================
LGB_FEATURES = [
    "dow_sin",
    "dow_cos",
    "week",
    "month",
    "month_sin",
    "month_cos",
    "is_holiday",
    "pre_holiday",
    "post_holiday",
    "lag_1",
    "lag_7",
    "lag_14",
    "roll_mean_7",
    "roll_std_7",
    "is_spike",
    "Region",
    "Product_Sub_Category",
]


def _build_dyn_features_from_history(history_raw: List[float], smooth_window: int = 7) -> Dict[str, float]:
    n = len(history_raw)
    if n == 0:
        raise ValueError("history_raw is empty")

    smooth_hist = []
    for i in range(n):
        w = history_raw[max(0, i - smooth_window + 1) : i + 1]
        smooth_hist.append(float(np.median(w)))

    def lag(k: int) -> float:
        idx = (n - 1) - k
        if idx < 0:
            return np.nan
        return smooth_hist[idx]

    idx_end = n - 2
    if idx_end < 0:
        roll_mean_7, roll_std_7 = np.nan, np.nan
    else:
        idx_start = max(0, idx_end - 7 + 1)
        seg = smooth_hist[idx_start : idx_end + 1]
        roll_mean_7 = float(np.mean(seg))
        roll_std_7 = float(np.std(seg, ddof=0))

    return {
        "lag_1": lag(1),
        "lag_7": lag(7),
        "lag_14": lag(14),
        "roll_mean_7": roll_mean_7,
        "roll_std_7": roll_std_7,
    }


def train_lightgbm(df_feat: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp) -> lgb.Booster:
    data = df_feat.sort_values("date").copy()

    train = data[data["date"] <= train_end].copy()
    val = data[(data["date"] > train_end) & (data["date"] <= val_end)].copy()

    if train.empty or val.empty:
        raise ValueError("Train or validation split is empty. Adjust dates/horizon/val_days.")

    for col in ["Region", "Product_Sub_Category"]:
        train[col] = train[col].astype("category")
        val[col] = val[col].astype("category")

    X_train = train[LGB_FEATURES]
    y_train = train["qty_net"].astype(float)
    X_val = val[LGB_FEATURES]
    y_val = val["qty_net"].astype(float)

    dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature=["Region", "Product_Sub_Category"])
    dval = lgb.Dataset(X_val, label=y_val, categorical_feature=["Region", "Product_Sub_Category"], reference=dtrain)

    params = {
        "objective": "regression",
        "metric": ["mae"],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "seed": 42,
    }

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(stopping_rounds=100)],
    )
    return model


def predict_lightgbm_recursive(
    df_feat: pd.DataFrame,
    model: lgb.Booster,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    smooth_window: int = 7,
) -> pd.DataFrame:
    data = df_feat.sort_values(["Region", "Product_Sub_Category", "date"]).copy()

    out_rows = []
    for (region, subcat), g in data.groupby(["Region", "Product_Sub_Category"]):
        g = g.sort_values("date").copy()

        hist = g[g["date"] < test_start].copy()
        fut = g[(g["date"] >= test_start) & (g["date"] <= test_end)].copy()

        if len(fut) == 0 or len(hist) < 16:
            continue

        history_raw = hist["qty_net"].astype(float).tolist()

        preds, dates, actuals = [], [], []
        for _, row in fut.iterrows():
            dyn = _build_dyn_features_from_history(history_raw, smooth_window=smooth_window)

            feat = {
                "dow_sin": row["dow_sin"],
                "dow_cos": row["dow_cos"],
                "week": row["week"],
                "month": row["month"],
                "month_sin": row["month_sin"],
                "month_cos": row["month_cos"],
                "is_holiday": row["is_holiday"],
                "pre_holiday": row["pre_holiday"],
                "post_holiday": row["post_holiday"],
                "lag_1": dyn["lag_1"],
                "lag_7": dyn["lag_7"],
                "lag_14": dyn["lag_14"],
                "roll_mean_7": dyn["roll_mean_7"],
                "roll_std_7": dyn["roll_std_7"],
                "is_spike": row.get("is_spike", 0),
                "Region": region,
                "Product_Sub_Category": subcat,
            }
            X = pd.DataFrame([feat])
            X["Region"] = X["Region"].astype("category")
            X["Product_Sub_Category"] = X["Product_Sub_Category"].astype("category")

            y_hat = float(model.predict(X, num_iteration=model.best_iteration)[0])
            y_hat = float(np.round(max(0.0, y_hat)))

            preds.append(y_hat)
            dates.append(row["date"])
            actuals.append(float(row["qty_net"]))

            history_raw.append(y_hat)

        out_rows.append(
            pd.DataFrame(
                {
                    "Region": region,
                    "Product_Sub_Category": subcat,
                    "date": dates,
                    "actual": actuals,
                    "lgb": preds,
                }
            )
        )

    if not out_rows:
        return pd.DataFrame(columns=["Region", "Product_Sub_Category", "date", "actual", "lgb"])
    return pd.concat(out_rows, ignore_index=True)


# ==========================================
# Plotting
# ==========================================
def plot_all_models_to_pdf(results_long: pd.DataFrame, model_cols: List[str], pdf_path: str) -> None:
    results_long = results_long.sort_values(["Region", "Product_Sub_Category", "date"]).copy()
    results_long["date"] = pd.to_datetime(results_long["date"])

    with PdfPages(pdf_path) as pdf:
        for (region, subcat), g in results_long.groupby(["Region", "Product_Sub_Category"]):
            g = g.sort_values("date").copy()
            if g.empty:
                continue

            y = g["actual"].values.astype(float)

            plt.figure(figsize=(12, 6))
            plt.plot(g["date"], g["actual"], label="actual")

            lines = []
            for m in model_cols:
                if m not in g.columns:
                    continue
                plt.plot(g["date"], g[m], label=m)
                fa, fb, _ = compute_fa_fb(y, g[m].values.astype(float))
                lines.append(f"{m:14s}  FA={fa:6.3f}  FB={fb:6.3f}")

            plt.title(f"Region: {region} | Sub Category: {fa_reshape(subcat)}")
            plt.xlabel("Date")
            plt.ylabel("Demand")
            plt.xticks(rotation=45)
            plt.grid(True)
            plt.legend(loc="upper right", fontsize=8)

            text = "\n".join(lines)
            plt.gcf().text(
                0.01,
                0.99,
                text,
                ha="left",
                va="top",
                fontsize=8,
                family="monospace",
                bbox=dict(boxstyle="round", alpha=0.1),
            )

            plt.tight_layout(rect=[0, 0, 1, 0.88])
            pdf.savefig()
            plt.close()


# ==========================================
# End-to-end pipeline
# ==========================================
def build_results_long(results_base: pd.DataFrame, results_lgb: pd.DataFrame) -> pd.DataFrame:
    df = results_base.merge(
        results_lgb[["Region", "Product_Sub_Category", "date", "lgb"]],
        on=["Region", "Product_Sub_Category", "date"],
        how="outer",
    )

    if "actual_x" in df.columns and "actual_y" in df.columns:
        df["actual"] = df["actual_x"].combine_first(df["actual_y"])
        df = df.drop(columns=["actual_x", "actual_y"])
    return df


def run_pipeline() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to Excel/CSV file")
    parser.add_argument("--horizon", type=int, default=14, help="Forecast horizon (days) for evaluation")
    parser.add_argument("--val_days", type=int, default=28, help="Validation window size (days) for LightGBM")
    parser.add_argument("--output_dir", default="outputs", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cfg = DataConfig(data_path=args.data)

    full_daily = load_and_aggregate_daily(cfg)
    full_daily["date"] = pd.to_datetime(full_daily["date"])
    max_date = full_daily["date"].max()

    test_end = max_date
    test_start = max_date - pd.Timedelta(days=args.horizon - 1)
    val_end = test_start - pd.Timedelta(days=1)
    train_end = val_end - pd.Timedelta(days=args.val_days)

    full_daily = add_outlier_caps_and_spikes(full_daily, train_end=train_end, val_end=val_end)

    df_feat = add_calendar_features(full_daily)
    df_feat = add_holiday_features(df_feat)
    df_feat = add_lag_rolling_features(df_feat, smooth_window=7)

    df_feat = df_feat.dropna(subset=["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7"]).reset_index(drop=True)

    full_daily_base = full_daily[["Region", "Product_Sub_Category", "date", "qty_net"]].copy()
    results_base = run_classical_models(full_daily_base, test_start=test_start, test_end=test_end, horizon=args.horizon)

    model = train_lightgbm(df_feat, train_end=train_end, val_end=val_end)
    results_lgb = predict_lightgbm_recursive(df_feat, model, test_start=test_start, test_end=test_end)

    results_long = build_results_long(results_base, results_lgb)
    results_long = results_long.sort_values(["Region", "Product_Sub_Category", "date"]).reset_index(drop=True)

    model_cols = ["naive", "seasonal_naive", "hw_add", "arima", "sarima", "prophet", "moving_avg", "lgb"]
    model_cols = [c for c in model_cols if c in results_long.columns]

    out_csv = os.path.join(args.output_dir, "forecasts_long.csv")
    results_long.to_csv(out_csv, index=False)

    metrics = final_fa_fb_calculation(results_long.dropna(subset=["actual"]), model_cols=model_cols)
    metrics_path = os.path.join(args.output_dir, "metrics_final_fa_fb.csv")
    metrics.to_csv(metrics_path, index=False)

    pdf_path = os.path.join(args.output_dir, "forecast_plots_all_models.pdf")
    plot_all_models_to_pdf(results_long.dropna(subset=["actual"]), model_cols=model_cols, pdf_path=pdf_path)

    print("Saved:", out_csv)
    print("Saved:", metrics_path)
    print("Saved:", pdf_path)
    print("\nFinal FA/FB (time → series → national):")
    print(metrics.to_string(index=False))
