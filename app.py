import os
import random
import re
import warnings
from calendar import month_name

# Request deterministic TensorFlow kernels before TensorFlow is imported.
# This helps make repeated training runs reproducible in the same environment.
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
os.environ.setdefault("PYTHONHASHSEED", "42")

RANDOM_SEED = 42

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="Load Forecast Studio | LSTM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- DESIGN -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#f5f7fa;}
[data-testid="stSidebar"] {background:#10243a;}
[data-testid="stSidebar"] * {color:#f4f7fb !important;}
.hero {background:linear-gradient(115deg,#10243a,#1b4965);padding:26px 30px;
       border-radius:17px;color:white;margin-bottom:20px;}
.hero h1 {color:white;margin:0 0 7px 0;font-size:29px;}
.hero p {color:#d7e5ef;margin:0;font-size:14px;}
div[data-testid="stMetric"] {background:white;padding:13px;border:1px solid #e5eaf0;border-radius:12px;}
.section-card {background:white;padding:18px;border:1px solid #e5eaf0;border-radius:14px;}
.stButton>button,.stDownloadButton>button {border-radius:9px;font-weight:600;}
</style>
""", unsafe_allow_html=True)

APP_VERSION = "3.0"
MONTH_LOOKUP = {m.lower(): i for i, m in enumerate(month_name) if m}
MONTH_LOOKUP.update({m[:3].lower(): i for i, m in enumerate(month_name) if m})


# ----------------------------- DATA HELPERS -----------------------------
def clean_columns(df):
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def read_files(files):
    """Read one or more CSV/Excel files and combine every Excel worksheet.

    If a worksheet or filename is a four-digit year (e.g. 2024.xlsx or
    a sheet named 2025), that year is attached to month-name-only records.
    """
    if not files:
        return None

    if not isinstance(files, (list, tuple)):
        files = [files]

    frames = []
    for uploaded in files:
        filename = uploaded.name
        lower_name = filename.lower()
        filename_year_match = re.search(r"(?<!\d)(19\d{2}|20\d{2}|21\d{2})(?!\d)", filename)
        filename_year = int(filename_year_match.group(1)) if filename_year_match else None

        if lower_name.endswith(".csv"):
            frame = pd.read_csv(uploaded)
            frame["_Source_File"] = filename
            month_date_cols = [c for c in frame.columns if "month" in str(c).lower() or "date" in str(c).lower()]
            month_values_include_year = any(
                frame[c].astype(str).str.contains(r"(?<!\d)(?:19|20|21)\d{2}(?!\d)", regex=True).any()
                for c in month_date_cols
            )
            if (filename_year is not None
                    and not any("year" in str(c).lower() for c in frame.columns)
                    and not month_values_include_year):
                frame["Year"] = filename_year
            frames.append(frame)
        elif lower_name.endswith((".xlsx", ".xls")):
            # sheet_name=None reads ALL worksheets, not only the first one.
            sheets = pd.read_excel(uploaded, sheet_name=None)
            for sheet_name, sheet_df in sheets.items():
                if sheet_df.empty:
                    continue
                frame = sheet_df.copy()
                has_year = any("year" in str(c).lower() for c in frame.columns)
                sheet_year_match = re.fullmatch(r"(19\d{2}|20\d{2}|21\d{2})", str(sheet_name).strip())
                sheet_year = int(sheet_year_match.group(1)) if sheet_year_match else None

                if not has_year:
                    month_date_cols = [
                        c for c in frame.columns
                        if "month" in str(c).lower() or "date" in str(c).lower()
                    ]
                    month_values_include_year = any(
                        frame[c].astype(str).str.contains(
                            r"(?<!\d)(?:19|20|21)\d{2}(?!\d)", regex=True
                        ).any()
                        for c in month_date_cols
                    )
                    inferred_year = sheet_year if sheet_year is not None else filename_year
                    # Do not add a filename/sheet year when Month already contains
                    # a full year (e.g. "January 2024"); doing so creates duplicates.
                    if inferred_year is not None and not month_values_include_year:
                        frame["Year"] = inferred_year

                frame["_Source_File"] = filename
                frame["_Source_Sheet"] = str(sheet_name)
                frames.append(frame)
        else:
            raise ValueError(f"Unsupported file type: {filename}. Upload CSV or Excel files.")

    if not frames:
        raise ValueError("No readable rows were found in the uploaded file(s).")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.columns = [str(c).strip() for c in combined.columns]

    # Excel exports sometimes contain merged Year cells; carry the year down.
    year_cols = [c for c in combined.columns if "year" in str(c).lower()]
    for col in year_cols:
        combined[col] = combined[col].replace(r"^\s*$", np.nan, regex=True).ffill()

    return combined


def find_year_columns(columns):
    """Return only clearly named year columns, never operational variables."""
    matches = []
    for col in columns:
        normalized = re.sub(r"[^a-z0-9]", "", str(col).lower())
        if normalized in {"year", "yyyy", "calendaryear", "yearvalue"}:
            matches.append(col)
    return matches


def numeric_clean(series):
    """Convert common spreadsheet number formats into numeric values."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    values = series.astype(str).str.strip()
    values = values.replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan})
    values = values.str.replace(",", "", regex=False)
    values = values.str.replace(r"[₱$]", "", regex=True)
    values = values.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(values, errors="coerce")


def month_number(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (pd.Timestamp,)):
        return value.month
    token = str(value).strip().lower()
    token_clean = re.sub(r"[^a-z]", "", token)
    if token_clean in MONTH_LOOKUP:
        return MONTH_LOOKUP[token_clean]
    try:
        number = int(float(token))
        return number if 1 <= number <= 12 else np.nan
    except Exception:
        parsed = pd.to_datetime(token, errors="coerce")
        return parsed.month if not pd.isna(parsed) else np.nan


def parse_months(df, month_col, year_col=None):
    values = df[month_col]
    if year_col and year_col in df.columns:
        months = values.map(month_number)
        years = numeric_clean(df[year_col])
        if months.isna().any() or years.isna().any():
            raise ValueError("Some Month or Year entries could not be recognized. Check the date columns.")
        if not years.mod(1).eq(0).all():
            raise ValueError("The Year column must contain whole years, such as 2022 or 2025.")
        if not months.between(1, 12).all():
            raise ValueError("Month values must be month names or numbers from 1 to 12.")
        return pd.PeriodIndex(
            [f"{int(y):04d}-{int(m):02d}" for y, m in zip(years, months)],
            freq="M",
        )

    parsed = []
    for value in values:
        if pd.isna(value):
            parsed.append(pd.NaT)
            continue
        if isinstance(value, (pd.Timestamp,)):
            parsed.append(pd.Period(value, freq="M"))
            continue
        text = str(value).strip()
        # Month names without a year are ambiguous; require a separate Year column.
        token = re.sub(r"[^a-z]", "", text.lower())
        if token in MONTH_LOOKUP:
            parsed.append(pd.NaT)
            continue
        dt = pd.to_datetime(text, errors="coerce")
        parsed.append(pd.Period(dt, freq="M") if not pd.isna(dt) else pd.NaT)

    result = pd.PeriodIndex(parsed, freq="M")
    if result.isna().any():
        raise ValueError(
            "The Month column contains values without a year or unrecognized dates. "
            "Use dates such as 2022-01, Jan-2022, or add a separate Year column."
        )
    return result


def prepare_dataset(main_df, month_col, target_col, year_col=None,
                    extra_df=None, extra_month_col=None, extra_year_col=None,
                    extra_selected_columns=None):
    main = clean_columns(main_df)
    periods = parse_months(main, month_col, year_col)
    target = numeric_clean(main[target_col])

    data = pd.DataFrame({
        "Month": periods.to_timestamp(),
        "Consumption_kWh": target.to_numpy(),
    })

    # Preserve the other columns in the main workbook as candidate predictors.
    excluded = {month_col, target_col}
    if year_col:
        excluded.add(year_col)
    for col in main.columns:
        if col not in excluded and col not in data.columns:
            data[col] = main[col].to_numpy()

    if data["Consumption_kWh"].isna().any():
        bad = list(np.where(data["Consumption_kWh"].isna())[0] + 2)
        raise ValueError(f"The selected kWh column has blank or invalid values near spreadsheet rows: {bad[:8]}.")

    if (data["Consumption_kWh"] < 0).any():
        raise ValueError("Negative kWh values were found. Check the selected target column.")

    if extra_df is not None:
        extra = clean_columns(extra_df)
        selected = list(extra_selected_columns or [])
        missing_selected = [c for c in selected if c not in extra.columns]
        if missing_selected:
            raise ValueError(f"Selected additional columns were not found: {missing_selected}")

        # Keep only the variables explicitly checked by the user.
        # Month/Year are used only to build the join key; do not merge the raw
        # key columns because that would create Month_x/Month_y and remove
        # the canonical Month column from the prepared dataset.
        key_columns = []
        if extra_month_col:
            key_columns.append(extra_month_col)
        if extra_year_col:
            key_columns.append(extra_year_col)
        extra = extra[key_columns + selected].copy()

        if extra_month_col:
            extra_periods = parse_months(
                clean_columns(extra_df), extra_month_col, extra_year_col
            )
            extra.insert(0, "_MonthKey", extra_periods.astype(str))
            data["_MonthKey"] = periods.astype(str)
            if extra["_MonthKey"].duplicated().any():
                duplicate_months = extra.loc[
                    extra["_MonthKey"].duplicated(keep=False), "_MonthKey"
                ].drop_duplicates().tolist()
                raise ValueError(
                    "Additional Variables contains duplicate months: "
                    + ", ".join(duplicate_months[:8])
                )
            # Drop raw Month/Year columns before joining. Keep only the key and
            # selected predictor columns so the main Month column stays intact.
            extra = extra.drop(columns=key_columns, errors="ignore")
            data = data.merge(extra, on="_MonthKey", how="left", validate="one_to_one")
            data.drop(columns="_MonthKey", inplace=True)
        else:
            if len(extra) != len(data):
                raise ValueError(
                    "Without a Month/date column, the additional file must have the same number "
                    "of rows as the main file. Add Month and Year columns to match by date."
                )
            for col in selected:
                data[col] = extra[col].to_numpy()

    data = data.sort_values("Month").reset_index(drop=True)
    if data["Month"].duplicated().any():
        duplicates = data.loc[data["Month"].duplicated(), "Month"].dt.strftime("%b %Y").tolist()
        raise ValueError(f"Duplicate monthly records found: {duplicates[:8]}.")

    return data


def metric_values(actual, predicted):
    """Return the four evaluation metrics used in the study.

    NMAE and NRMSE are normalized by the range of the actual values and
    expressed as percentages. If the actual test values have no range,
    normalized metrics are reported as NaN because the denominator is zero.
    """
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    value_range = float(np.max(actual) - np.min(actual)) if len(actual) else 0.0

    if value_range > 0:
        nmae = float((mae / value_range) * 100)
        nrmse = float((rmse / value_range) * 100)
    else:
        nmae = np.nan
        nrmse = np.nan

    nonzero = actual != 0
    mape = (
        float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
        if nonzero.any() else np.nan
    )
    return {"MAE": mae, "NMAE": nmae, "NRMSE": nrmse, "MAPE": mape, "RMSE": rmse}


def make_sequences(features, target_scaled, lookback, start, end):
    X, y, positions = [], [], []
    for pos in range(max(lookback, start), end):
        X.append(features[pos - lookback:pos])
        y.append(target_scaled[pos, 0])
        positions.append(pos)
    return np.asarray(X), np.asarray(y), np.asarray(positions)



def forecast_operational_variables(data, selected_features, future_months):
    """Project each selected predictor from its own historical monthly pattern.

    Uses seasonal-naive values from 12 months earlier when available. If the
    dataset is shorter than 12 months, uses the historical median for that
    variable and labels that fallback in the output.
    """
    future_months = pd.DatetimeIndex(pd.to_datetime(future_months))
    result = pd.DataFrame({"Month": future_months})
    methods = {}
    for col in selected_features:
        values = numeric_clean(data[col]).astype(float)
        valid = values.dropna()
        if valid.empty:
            raise ValueError(f"Selected predictor '{col}' has no usable historical values.")
        projected = []
        method = "Same month, previous year (seasonal naive)"
        for month in future_months:
            prior_month = month - pd.DateOffset(years=1)
            match = data.loc[
                pd.to_datetime(data["Month"]).dt.to_period("M") == prior_month.to_period("M"), col
            ]
            match = numeric_clean(match).dropna()
            if not match.empty:
                value = float(match.iloc[-1])
            else:
                value = float(valid.median())
                method = "Historical median (fallback; fewer than 12 months available)"
            projected.append(value)
        result[col] = projected
        methods[col] = method
    return result, methods


def build_lstm_model(lookback, n_features, units, dropout):
    """LSTM for past history plus same-month operational inputs."""
    import tensorflow as tf
    from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    history_input = Input(shape=(lookback, n_features), name="historical_sequence")
    x = LSTM(units, return_sequences=True)(history_input)
    x = Dropout(dropout)(x)
    x = LSTM(max(8, units // 2))(x)
    x = Dropout(dropout)(x)

    # Keep a current-month input branch even when no predictors are selected.
    current_input = Input(shape=(max(1, n_features - 1),), name="current_month_predictors")
    merged = Concatenate()([x, current_input])
    output = Dense(1, name="predicted_kwh")(merged)
    model = Model(inputs=[history_input, current_input], outputs=output)
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model


def make_dual_sequences(x_scaled, predictor_scaled, y_scaled, lookback, start, end):
    X_history, X_current, y, positions = [], [], [], []
    for pos in range(max(lookback, start), end):
        X_history.append(x_scaled[pos - lookback:pos])
        if predictor_scaled.shape[1]:
            X_current.append(predictor_scaled[pos])
        else:
            X_current.append(np.zeros(1, dtype=float))
        y.append(y_scaled[pos, 0])
        positions.append(pos)
    return (np.asarray(X_history), np.asarray(X_current),
            np.asarray(y), np.asarray(positions))


def recursive_forecast(model, work, selected_features, lookback, horizon, x_scaler, y_scaler,
                       predictor_scaler):
    """Forecast predictors first, then feed each month's predictors directly to its kWh prediction."""
    last_date = pd.Timestamp(work["Month"].iloc[-1])
    future_months = pd.date_range(
        last_date + pd.offsets.MonthBegin(1), periods=int(horizon), freq="MS"
    )
    projected_predictors, methods = forecast_operational_variables(
        work, selected_features, future_months
    )

    feature_cols = ["Consumption_kWh"] + list(selected_features)
    history_scaled = x_scaler.transform(work[feature_cols].to_numpy(dtype=float))
    predictions = []

    for _, future_row in projected_predictors.iterrows():
        seq = history_scaled[-lookback:].reshape(1, lookback, len(feature_cols))
        if selected_features:
            current_raw = np.asarray(
                [[float(future_row[col]) for col in selected_features]], dtype=float
            )
            current_scaled = predictor_scaler.transform(current_raw)
        else:
            current_scaled = np.zeros((1, 1), dtype=float)

        pred_scaled = float(model.predict([seq, current_scaled], verbose=0)[0, 0])
        pred_kwh = float(y_scaler.inverse_transform([[pred_scaled]])[0, 0])
        predictions.append(pred_kwh)

        new_raw = np.asarray([[pred_kwh] + [
            float(future_row[col]) for col in selected_features
        ]], dtype=float)
        new_scaled = x_scaler.transform(new_raw)
        history_scaled = np.vstack([history_scaled, new_scaled])

    forecast = pd.DataFrame({"Month": future_months, "Forecast_kWh": predictions})
    for col in selected_features:
        forecast[f"Projected_{col}"] = projected_predictors[col].to_numpy()
    return forecast, projected_predictors, methods


def _prepare_model_data(data, selected_features):
    target_col = "Consumption_kWh"
    feature_cols = [target_col] + list(selected_features)
    work = data[["Month"] + feature_cols].copy().sort_values("Month").reset_index(drop=True)
    for col in feature_cols:
        work[col] = numeric_clean(work[col])
    if work[target_col].isna().any():
        raise ValueError("The kWh target contains missing values. Correct these before training.")
    if (work[target_col] < 0).any():
        raise ValueError("Negative kWh values were found.")
    for col in selected_features:
        work[col] = work[col].ffill()
        median_value = work[col].median()
        if pd.isna(median_value):
            raise ValueError(f"Selected predictor '{col}' has no usable numeric values.")
        work[col] = work[col].fillna(float(median_value))
    return work, feature_cols


def train_lstm(data, selected_features, lookback, test_size, epochs, units, dropout, horizon,
               future_predictors=None):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    try:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow could not be loaded. Check the TensorFlow version and deployment Python version. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc

    work, feature_cols = _prepare_model_data(data, selected_features)
    n = len(work)
    split = n - int(test_size)
    if split <= lookback + 3:
        raise ValueError(
            f"Not enough training history: {n} months, {test_size} test months, "
            f"and lookback {lookback}. Reduce lookback/test size."
        )

    raw_x = work[feature_cols].to_numpy(dtype=float)
    raw_y = work[["Consumption_kWh"]].to_numpy(dtype=float)
    x_scaler, y_scaler = MinMaxScaler(), MinMaxScaler()
    x_scaler.fit(raw_x[:split])
    y_scaler.fit(raw_y[:split])
    x_scaled = x_scaler.transform(raw_x)
    y_scaled = y_scaler.transform(raw_y)

    if selected_features:
        predictor_scaler = MinMaxScaler()
        predictor_scaler.fit(work[selected_features].to_numpy(dtype=float)[:split])
        predictor_scaled = predictor_scaler.transform(work[selected_features].to_numpy(dtype=float))
    else:
        predictor_scaler = None
        predictor_scaled = np.zeros((n, 0), dtype=float)

    Xh_train, Xc_train, y_train, _ = make_dual_sequences(
        x_scaled, predictor_scaled, y_scaled, lookback, lookback, split
    )
    Xh_test, Xc_test, _, test_positions = make_dual_sequences(
        x_scaled, predictor_scaled, y_scaled, lookback, split, n
    )
    if len(Xh_train) < 5 or len(Xh_test) == 0:
        raise ValueError("Too few training/test sequences. Reduce lookback or test months.")

    model = build_lstm_model(lookback, len(feature_cols), units, dropout)
    callbacks = [EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)]
    fit_args = dict(
        epochs=int(epochs), batch_size=min(8, len(Xh_train)),
        verbose=0, shuffle=False
    )
    if len(Xh_train) >= 12:
        fit_args["validation_split"] = 0.15
        fit_args["callbacks"] = callbacks
    model.fit([Xh_train, Xc_train], y_train, **fit_args)

    test_scaled_pred = model.predict([Xh_test, Xc_test], verbose=0)
    test_pred = y_scaler.inverse_transform(test_scaled_pred).ravel()
    test_actual = work["Consumption_kWh"].to_numpy()[test_positions]
    metrics = metric_values(test_actual, test_pred)

    effect_rows = []
    baseline_mae = float(mean_absolute_error(test_actual, test_pred))
    for j, feature in enumerate(selected_features):
        permuted_current = Xc_test.copy()
        shuffled = permuted_current[:, j].copy()
        np.random.default_rng(RANDOM_SEED + j).shuffle(shuffled)
        permuted_current[:, j] = shuffled
        perm_pred = y_scaler.inverse_transform(
            model.predict([Xh_test, permuted_current], verbose=0)
        ).ravel()
        perm_mae = float(mean_absolute_error(test_actual, perm_pred))
        effect_rows.append({
            "Variable": feature,
            "MAE_after_shuffling_kWh": perm_mae,
            "MAE_increase_kWh": perm_mae - baseline_mae,
        })
    feature_effects = pd.DataFrame(effect_rows)
    if not feature_effects.empty:
        feature_effects = feature_effects.sort_values(
            "MAE_increase_kWh", ascending=False
        ).reset_index(drop=True)

    # Refit scalers and model on all available historical data for final forecast.
    # The test model remains the one used for reported test metrics.
    full_x_scaler, full_y_scaler = MinMaxScaler(), MinMaxScaler()
    full_x = full_x_scaler.fit_transform(raw_x)
    full_y = full_y_scaler.fit_transform(raw_y)
    if selected_features:
        full_predictor_scaler = MinMaxScaler()
        full_predictor_scaler.fit(work[selected_features].to_numpy(dtype=float))
        full_predictor_scaled = full_predictor_scaler.transform(
            work[selected_features].to_numpy(dtype=float)
        )
    else:
        full_predictor_scaler = None
        full_predictor_scaled = np.zeros((n, 0), dtype=float)
    Xh_full, Xc_full, y_full, _ = make_dual_sequences(
        full_x, full_predictor_scaled, full_y, lookback, lookback, n
    )
    tf.keras.backend.clear_session()
    final_model = build_lstm_model(lookback, len(feature_cols), units, dropout)
    final_args = dict(
        epochs=int(epochs), batch_size=min(8, len(Xh_full)),
        verbose=0, shuffle=False
    )
    if len(Xh_full) >= 12:
        final_args["callbacks"] = [EarlyStopping(monitor="loss", patience=12, restore_best_weights=True)]
    final_model.fit([Xh_full, Xc_full], y_full, **final_args)

    forecast, projected_predictors, projection_methods = recursive_forecast(
        final_model, work, selected_features, lookback, horizon,
        full_x_scaler, full_y_scaler, full_predictor_scaler
    )
    evaluation = pd.DataFrame({
        "Month": work["Month"].iloc[test_positions].to_numpy(),
        "Actual_kWh": test_actual,
        "Predicted_kWh": test_pred,
        "Absolute_Error_kWh": np.abs(test_actual - test_pred),
    })
    return final_model, metrics, evaluation, forecast, None, feature_effects, projected_predictors, projection_methods


def train_lstm_for_actual_comparison(data, selected_features, lookback, epochs, units, dropout,
                                     actual_periods, future_predictors=None):
    """Train on all historical records and predict consecutive comparison months."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except Exception as exc:
        raise RuntimeError(f"TensorFlow could not be loaded: {type(exc).__name__}: {exc}") from exc

    work, feature_cols = _prepare_model_data(data, selected_features)
    if len(work) <= lookback + 3:
        raise ValueError("Not enough training records. Reduce lookback or provide more historical months.")

    raw_x = work[feature_cols].to_numpy(dtype=float)
    raw_y = work[["Consumption_kWh"]].to_numpy(dtype=float)
    x_scaler, y_scaler = MinMaxScaler(), MinMaxScaler()
    x_scaled = x_scaler.fit_transform(raw_x)
    y_scaled = y_scaler.fit_transform(raw_y)
    if selected_features:
        predictor_scaler = MinMaxScaler()
        predictor_scaled = predictor_scaler.fit_transform(
            work[selected_features].to_numpy(dtype=float)
        )
    else:
        predictor_scaler = None
        predictor_scaled = np.zeros((len(work), 0), dtype=float)

    Xh, Xc, y, _ = make_dual_sequences(
        x_scaled, predictor_scaled, y_scaled, lookback, lookback, len(work)
    )
    if len(Xh) < 5:
        raise ValueError("Too few training sequences. Reduce lookback.")
    model = build_lstm_model(lookback, len(feature_cols), units, dropout)
    fit_args = dict(epochs=int(epochs), batch_size=min(8, len(Xh)), verbose=0, shuffle=False)
    if len(Xh) >= 12:
        from tensorflow.keras.callbacks import EarlyStopping
        fit_args["callbacks"] = [EarlyStopping(monitor="loss", patience=12, restore_best_weights=True)]
    model.fit([Xh, Xc], y, **fit_args)

    periods = pd.PeriodIndex(actual_periods, freq="M")
    last_period = pd.Period(pd.Timestamp(work["Month"].iloc[-1]), freq="M")
    expected = pd.period_range(last_period + 1, periods=len(periods), freq="M")
    if not periods.equals(expected):
        raise ValueError(
            "Comparison actuals must be consecutive months beginning immediately after "
            f"the last training month ({(last_period + 1).strftime('%B %Y')})."
        )
    forecast, projected_predictors, _ = recursive_forecast(
        model, work, selected_features, lookback, len(periods),
        x_scaler, y_scaler, predictor_scaler
    )
    return forecast[["Month", "Forecast_kWh"]].rename(
        columns={"Forecast_kWh": "Predicted_kWh"}
    )


def set_extra_column_selection(columns, selected):
    """Callback used by the Select all / Clear all buttons."""
    for column in columns:
        st.session_state[f"include_extra_{column}"] = selected


def header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.markdown("## 📈 Load Forecast Studio")
    st.caption("LSTM Edition")
    st.markdown("---")
    page = st.radio("NAVIGATION", ["Home", "Forecast & Evaluation", "How to Use", "About"])
    st.markdown("---")
    st.caption("Monthly electricity consumption forecasting")
    st.caption(f"Version {APP_VERSION}")


if "prepared_df" not in st.session_state:
    st.session_state.prepared_df = None
if "evaluation_result" not in st.session_state:
    st.session_state.evaluation_result = None
if "forecast_result" not in st.session_state:
    st.session_state.forecast_result = None
if "comparison_actuals" not in st.session_state:
    st.session_state.comparison_actuals = None
if "comparison_result" not in st.session_state:
    st.session_state.comparison_result = None


# ----------------------------- HOME -----------------------------
if page == "Home":
    header("Understand your electricity consumption.",
           "Prepare monthly electricity and operational records, then generate an LSTM-based forecast.")

    st.write(
        "Upload one combined spreadsheet containing monthly kWh and operational variables, "
        "or upload a separate file for additional variables. You may also upload a separate actual-kWh file "
        "to compare model predictions with real consumption. The comparison period is user-defined, not fixed to a particular year."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("### 1. Main dataset")
        main_files = st.file_uploader(
            "Upload one or more CSV/Excel files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="main_upload",
            help="You may upload multiple yearly files. Every worksheet in each Excel file will also be read.",
        )
    with right:
        st.markdown("### 2. Additional variables (optional)")
        extra_files = st.file_uploader(
            "Upload one or more additional-variable files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="extra_upload",
            help="Optional. You may upload multiple yearly files. Include Month and Year, or use year-named files/sheets.",
        )

    st.markdown("### 3. Actual data for prediction comparison (optional)")
    st.caption(
        "Upload a separate file containing actual monthly kWh values for the period you want to compare "
        "against the model's predictions. This is not restricted to 2026; any later period can be used. "
        "These records are kept separate from model training."
    )
    comparison_file = st.file_uploader(
        "Upload actual comparison data (CSV/Excel)",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=False,
        key="comparison_actual_upload",
    )
    if comparison_file is not None:
        try:
            comparison_raw = clean_columns(read_files(comparison_file))
            comparison_cols = list(comparison_raw.columns)
            date_candidates = [c for c in comparison_cols if "month" in c.lower() or "date" in c.lower()]
            kwh_candidates = [c for c in comparison_cols if "kwh" in c.lower() or "consumption" in c.lower()]
            st.markdown("#### Select columns in the actual comparison file")
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                comp_month_col = st.selectbox(
                    "Actual Month/date column", comparison_cols,
                    index=comparison_cols.index(date_candidates[0]) if date_candidates else 0,
                    key="comparison_month_column",
                )
            comp_year_candidates = find_year_columns(comparison_cols)
            with cc2:
                if comp_year_candidates:
                    comp_year_col = st.selectbox("Actual Year column (if separate)", comp_year_candidates,
                                                 key="comparison_year_column")
                else:
                    comp_year_col = None
                    st.caption("Year will be read from the date/month values.")
            with cc3:
                comp_target_default = kwh_candidates[0] if kwh_candidates else comparison_cols[-1]
                comp_target_col = st.selectbox("Actual consumption (kWh)", comparison_cols,
                                               index=comparison_cols.index(comp_target_default),
                                               key="comparison_target_column")
            comp_periods = parse_months(comparison_raw, comp_month_col, comp_year_col)
            comp_values = numeric_clean(comparison_raw[comp_target_col])
            if comp_values.isna().any() or (comp_values < 0).any():
                raise ValueError("Actual kWh values must be numeric, nonblank, and nonnegative.")
            comparison_actuals = pd.DataFrame({"Month": comp_periods.to_timestamp(),
                                               "Actual_kWh": comp_values.to_numpy()})
            if comparison_actuals["Month"].duplicated().any():
                raise ValueError("The actual comparison file contains duplicate months.")
            comparison_actuals = comparison_actuals.sort_values("Month").reset_index(drop=True)
            st.session_state.comparison_actuals = comparison_actuals
            st.success(f"Actual comparison data loaded: {len(comparison_actuals)} monthly records.")
            st.dataframe(comparison_actuals, use_container_width=True)
        except Exception as exc:
            st.session_state.comparison_actuals = None
            st.error(f"Could not prepare actual comparison data: {exc}")
    else:
        st.session_state.comparison_actuals = None

    if main_files:
        try:
            main_df = clean_columns(read_files(main_files))
            st.session_state.main_df = main_df
            st.success(
                f"Main dataset loaded: {len(main_df):,} rows, "
                f"{len(main_df.columns)} columns, from {len(main_files)} file(s) and all readable worksheets."
            )
        except Exception as exc:
            st.error(f"Could not read the main dataset: {exc}")
            st.session_state.main_df = None

    if extra_files:
        try:
            st.session_state.extra_df = clean_columns(read_files(extra_files))
            st.success(
                f"Additional dataset loaded: {len(st.session_state.extra_df):,} rows "
                f"from {len(extra_files)} file(s) and all readable worksheets."
            )
        except Exception as exc:
            st.error(f"Could not read the additional dataset: {exc}")
            st.session_state.extra_df = None

    main_df = st.session_state.get("main_df")
    if main_df is not None:
        st.markdown("### Preview main dataset")
        st.caption(
            f"Showing all {len(main_df):,} uploaded rows and {len(main_df.columns)} columns. "
            "Scroll inside the table to inspect later years."
        )
        st.dataframe(main_df, use_container_width=True, height=420)

        columns = list(main_df.columns)
        month_candidates = [c for c in columns if "month" in c.lower() or "date" in c.lower()]
        year_candidates = find_year_columns(columns)

        # Year coverage is calculated after the user selects the actual date/year columns.
        target_candidates = [c for c in columns if "kwh" in c.lower() or "consumption" in c.lower()]

        c1, c2, c3 = st.columns(3)
        with c1:
            month_col = st.selectbox(
                "Month/date column", columns,
                index=columns.index(month_candidates[0]) if month_candidates else 0,
                key="main_month_column",
            )
        with c2:
            if year_candidates:
                year_col = st.selectbox(
                    "Separate Year column (if needed)",
                    year_candidates,
                    index=0,
                    key="main_year_column",
                    help="Only columns explicitly named Year are listed here.",
                )
            else:
                year_col = None
                st.selectbox(
                    "Separate Year column (if needed)",
                    ["Not needed — infer from date/month or worksheet"],
                    disabled=True,
                    key="main_year_column_not_needed",
                )
        with c3:
            target_default = target_candidates[0] if target_candidates else columns[-1]
            target_col = st.selectbox(
                "Electricity consumption (kWh)", columns,
                index=columns.index(target_default),
                key="main_target_column",
            )

        try:
            selected_periods = parse_months(main_df, month_col, year_col)
            year_counts = pd.Series(selected_periods.year).value_counts().sort_index()
            coverage = pd.DataFrame({
                "Year": year_counts.index.astype(int),
                "Monthly records": year_counts.values,
            })
            st.markdown("#### Main dataset year coverage")
            st.dataframe(coverage, hide_index=True, use_container_width=True)
            st.caption(
                f"Detected coverage: {selected_periods.min()} to {selected_periods.max()} "
                f"({len(selected_periods):,} records across {year_counts.size} year(s))."
            )
        except Exception as date_error:
            st.warning(f"Year coverage cannot be confirmed yet: {date_error}")

        extra_df = st.session_state.get("extra_df")
        extra_month_col = None
        extra_year_col = None
        selected_extra_columns = []
        if extra_df is not None:
            st.markdown("### Preview additional variables")
            st.caption(
                f"Showing all {len(extra_df):,} uploaded rows and {len(extra_df.columns)} columns."
            )
            st.dataframe(extra_df, use_container_width=True, height=420)
            extra_cols = list(extra_df.columns)
            extra_month_candidates = [c for c in extra_cols if "month" in c.lower() or "date" in c.lower()]
            extra_year_candidates = find_year_columns(extra_cols)

            # Checklist: upload the complete additional workbook, then choose which
            # variable columns are allowed into the prepared modeling dataset.
            excluded_extra_keys = set(extra_month_candidates + extra_year_candidates)
            excluded_extra_keys.update(
                c for c in extra_cols
                if str(c).startswith("_Source_") or str(c).strip().lower() in {"unnamed: 0", "index"}
            )
            extra_variable_candidates = [
                c for c in extra_cols
                if c not in excluded_extra_keys
                and numeric_clean(extra_df[c]).notna().any()
            ]

            st.markdown("#### Choose which additional variables to include")
            st.caption(
                "The whole file is uploaded and previewed, but only checked variables will be added "
                "to the prepared dataset and offered as model predictors."
            )
            if extra_variable_candidates:
                for column in extra_variable_candidates:
                    state_key = f"include_extra_{column}"
                    if state_key not in st.session_state:
                        st.session_state[state_key] = True

                select_all_col, clear_all_col, selected_count_col = st.columns([1, 1, 2])
                with select_all_col:
                    st.button(
                        "Select all",
                        key="select_all_extra_variables",
                        on_click=set_extra_column_selection,
                        args=(extra_variable_candidates, True),
                    )
                with clear_all_col:
                    st.button(
                        "Clear all",
                        key="clear_all_extra_variables",
                        on_click=set_extra_column_selection,
                        args=(extra_variable_candidates, False),
                    )

                checklist_cols = st.columns(2)
                selected_extra_columns = []
                for idx, column in enumerate(extra_variable_candidates):
                    with checklist_cols[idx % 2]:
                        st.checkbox(
                            str(column),
                            key=f"include_extra_{column}",
                            help="Include this variable in the prepared dataset. You can still choose whether to use it for model training later.",
                        )
                    if st.session_state.get(f"include_extra_{column}", False):
                        selected_extra_columns.append(column)

                with selected_count_col:
                    st.metric(
                        "Variables selected",
                        f"{len(selected_extra_columns)} / {len(extra_variable_candidates)}",
                    )
            else:
                selected_extra_columns = []
                st.info("No numeric additional-variable columns were detected for the checklist.")

            st.session_state.selected_extra_columns = selected_extra_columns

            if extra_month_candidates:
                ec1, ec2 = st.columns(2)
                with ec1:
                    extra_month_col = st.selectbox(
                        "Additional file Month/date column",
                        extra_cols,
                        index=extra_cols.index(extra_month_candidates[0]),
                        key="additional_month_column",
                    )
                with ec2:
                    if extra_year_candidates:
                        extra_year_col = st.selectbox(
                            "Additional file Year column",
                            extra_year_candidates,
                            index=0,
                            key="additional_year_column",
                            help="Only columns explicitly named Year are listed here.",
                        )
                    else:
                        extra_year_col = None
                        st.selectbox(
                            "Additional file Year column",
                            ["Not needed — infer from date/month or worksheet"],
                            disabled=True,
                            key="additional_year_column_not_needed",
                        )
                try:
                    extra_periods = parse_months(extra_df, extra_month_col, extra_year_col)
                    extra_year_counts = pd.Series(extra_periods.year).value_counts().sort_index()
                    extra_coverage = pd.DataFrame({
                        "Year": extra_year_counts.index.astype(int),
                        "Monthly records": extra_year_counts.values,
                    })
                    st.markdown("#### Additional variables year coverage")
                    st.dataframe(extra_coverage, hide_index=True, use_container_width=True)
                    st.caption(
                        f"Detected additional-data coverage: {extra_periods.min()} to {extra_periods.max()} "
                        f"({len(extra_periods):,} records across {extra_year_counts.size} year(s))."
                    )
                except Exception as date_error:
                    st.warning(f"Additional-data year coverage cannot be confirmed yet: {date_error}")
            else:
                st.warning(
                    "No Month/date column found in Additional Variables. "
                    "Rows will be matched by row order, so confirm that both files are aligned exactly."
                )

        if st.button("Validate and Prepare Dataset", type="primary", use_container_width=True):
            try:
                prepared = prepare_dataset(
                    main_df, month_col, target_col, year_col,
                    extra_df, extra_month_col, extra_year_col,
                    selected_extra_columns,
                )
                st.session_state.prepared_df = prepared
                st.session_state.evaluation_result = None
                st.session_state.forecast_result = None
                st.session_state.comparison_result = None
                st.success("Dataset successfully prepared.")
            except Exception as exc:
                st.session_state.prepared_df = None
                st.error(f"Dataset validation failed: {exc}")

    prepared = st.session_state.prepared_df
    if prepared is not None:
        st.markdown("### Prepared monthly dataset")
        st.dataframe(prepared, use_container_width=True)
        st.success(
            f"{len(prepared)} monthly records | "
            f"{prepared['Month'].min():%b %Y} to {prepared['Month'].max():%b %Y}"
        )
        expected = pd.date_range(prepared["Month"].min(), prepared["Month"].max(), freq="MS")
        missing = expected.difference(pd.DatetimeIndex(prepared["Month"]))
        if len(missing):
            st.warning("Missing months detected: " + ", ".join(x.strftime("%b %Y") for x in missing))
        else:
            st.success("No missing months detected in the covered period.")
        st.info("Next: open Forecast & Evaluation, choose predictors, and configure the LSTM.")


# ----------------------------- FORECAST -----------------------------
elif page == "Forecast & Evaluation":
    header("Forecast & Evaluation",
           "Train the LSTM, inspect historical test performance, and estimate future monthly kWh.")

    data = st.session_state.prepared_df
    if data is None:
        st.warning("Prepare your dataset first on the Home page.")
        st.stop()

    possible_features = [
        c for c in data.columns
        if c not in ["Month", "Consumption_kWh", "_Source_File", "_Source_Sheet"]
        and pd.api.types.is_numeric_dtype(numeric_clean(data[c]))
        and numeric_clean(data[c]).notna().any()
    ]

    st.markdown("### 1. Select operational predictors")
    st.caption(
        "Choose only variables that are relevant and consistently recorded. "
        "Avoid using electricity amount or cost per kWh as predictors unless you have a clear research reason."
    )
    selected_features = []
    if possible_features:
        st.caption("Tick the variables you want the LSTM to use. You can select all, a few, or just one.")
        select_all_col, clear_col, count_col = st.columns([1, 1, 2])

        # Set checkbox states before creating the checkbox widgets.
        with select_all_col:
            if st.button("Select all", use_container_width=True, key="select_all_predictors"):
                for feature in possible_features:
                    st.session_state[f"predictor_choice_{feature}"] = True
        with clear_col:
            if st.button("Deselect all", use_container_width=True, key="clear_all_predictors"):
                for feature in possible_features:
                    st.session_state[f"predictor_choice_{feature}"] = False

        feature_cols = st.columns(3)
        for i, feature in enumerate(possible_features):
            state_key = f"predictor_choice_{feature}"
            if state_key not in st.session_state:
                st.session_state[state_key] = False
            with feature_cols[i % 3]:
                checked = st.checkbox(str(feature), key=state_key)
                if checked:
                    selected_features.append(feature)

        with count_col:
            st.metric("Selected variables", f"{len(selected_features)} / {len(possible_features)}")
        if selected_features:
            st.caption("Included: " + ", ".join(map(str, selected_features)))
        else:
            st.info("No additional predictors selected. The model will use historical kWh only.")
        if selected_features:
            st.info(
                "Each selected predictor is supplied to a dedicated same-month input branch of the LSTM, in addition "
                "to the historical sequence. Its relationship with kWh is learned from the uploaded history; "
                "the model does not force a positive or negative causal effect."
            )
    else:
        st.info("No numeric predictors found. The model will use historical kWh only.")

    st.markdown("### 2. Future operational variables")
    st.info(
        "No separate future operational file is required. The app first projects each selected "
        "operational variable from its own historical pattern (same month in the previous year, "
        "when available), then passes that month's projected values directly into the LSTM to predict kWh."
    )


    st.markdown("### 3. LSTM settings")
    a, b, c = st.columns(3)
    with a:
        lookback = st.number_input("Lookback (months)", min_value=2, max_value=24, value=6, step=1)
    with b:
        default_test = min(6, max(2, len(data) // 5))
        test_size = st.number_input("Test months", min_value=1, max_value=max(1, len(data) - 8),
                                    value=min(default_test, max(1, len(data) - 8)), step=1)
    with c:
        horizon = st.selectbox("Forecast horizon", [1, 2, 3, 6, 9, 12], index=5)

    d, e, f = st.columns(3)
    with d:
        epochs = st.number_input("Maximum epochs", min_value=10, max_value=300, value=100, step=10)
    with e:
        units = st.selectbox("LSTM units", [16, 24, 32, 48, 64], index=3)
    with f:
        dropout = st.slider("Dropout rate", 0.0, 0.5, 0.1, 0.05)

    st.markdown("### 4. Evaluation and future-data assumptions")
    st.info(
        "Historical evaluation is chronological. For future forecasting, the app estimates each selected "
        "operational variable using its historical monthly pattern, then feeds the projected value for that "
        "same month into the LSTM. When 12 months of history are available, it uses the same month from "
        "the previous year (seasonal-naive projection). These are estimates, not actual operating records."
    )

    if st.button("Train LSTM and Generate Forecast", type="primary", use_container_width=True):
        try:
            if len(data) <= int(lookback) + int(test_size) + 5:
                raise ValueError("There are too few records for the selected lookback and test size. Reduce one or upload more months.")
            with st.spinner("Training LSTM model..."):
                (model, metrics, evaluation, forecast, history, feature_effects,
                 projected_predictors, projection_methods) = train_lstm(
                    data, selected_features, int(lookback), int(test_size),
                    int(epochs), int(units), float(dropout), int(horizon)
                )
            st.session_state.evaluation_result = {
                "metrics": metrics,
                "evaluation": evaluation,
                "features": selected_features,
                "lookback": int(lookback),
                "test_size": int(test_size),
                "feature_effects": feature_effects,
                "projected_predictors": projected_predictors,
                "projection_methods": projection_methods,
            }
            st.session_state.forecast_result = forecast
            comparison_actuals = st.session_state.get("comparison_actuals")
            st.session_state.comparison_result = None
            if comparison_actuals is not None and not comparison_actuals.empty:
                with st.spinner("Training on all main-dataset records and comparing with uploaded actuals..."):
                    comparison_predictions = train_lstm_for_actual_comparison(
                        data, selected_features, int(lookback), int(epochs),
                        int(units), float(dropout),
                        pd.PeriodIndex(pd.to_datetime(comparison_actuals["Month"]), freq="M")
                    )
                comparison = comparison_actuals.merge(comparison_predictions, on="Month", how="inner", validate="one_to_one")
                if len(comparison) != len(comparison_actuals):
                    raise ValueError("Some uploaded actual months could not be matched with model predictions.")
                comparison["Absolute_Error_kWh"] = np.abs(comparison["Actual_kWh"] - comparison["Predicted_kWh"])
                st.session_state.comparison_result = {
                    "data": comparison,
                    "metrics": metric_values(comparison["Actual_kWh"], comparison["Predicted_kWh"]),
                }
            st.success("LSTM training and forecasting completed.")
        except Exception as exc:
            st.error(f"Unable to complete forecasting: {exc}")

    result = st.session_state.evaluation_result
    forecast = st.session_state.forecast_result
    if result is not None and forecast is not None:
        st.markdown("---")
        st.markdown("### Model performance on the historical test period")
        metric_cols = st.columns(4)
        metric_cols[0].metric("MAE", f"{result['metrics']['MAE']:,.2f} kWh")
        metric_cols[1].metric(
            "NMAE",
            "N/A" if np.isnan(result["metrics"]["NMAE"]) else f"{result['metrics']['NMAE']:.2f}%",
        )
        metric_cols[2].metric(
            "NRMSE",
            "N/A" if np.isnan(result["metrics"]["NRMSE"]) else f"{result['metrics']['NRMSE']:.2f}%",
        )
        metric_cols[3].metric(
            "MAPE",
            "N/A" if np.isnan(result["metrics"]["MAPE"]) else f"{result['metrics']['MAPE']:.2f}%",
        )

        with st.expander("How should I interpret these metrics?"):
            st.markdown("""
            - **MAE:** average absolute prediction error, expressed in kWh. Lower is better.
            - **NMAE:** MAE normalized by the range of actual test values and expressed as a percentage. Lower is better.
            - **NRMSE:** RMSE normalized by the range of actual test values and expressed as a percentage. Lower is better.
            - **MAPE:** average absolute percentage error. It excludes actual values equal to zero.

            NMAE and NRMSE are not available when all actual test values are identical because their normalization range is zero. These scores describe the selected historical test period and do not guarantee future accuracy.
            """)

        evaluation = result["evaluation"].copy()
        st.markdown("### Historical test results")
        display_eval = evaluation.copy()
        display_eval["Month"] = pd.to_datetime(display_eval["Month"]).dt.strftime("%B %Y")
        st.dataframe(display_eval, use_container_width=True)

        if not result["feature_effects"].empty:
            st.markdown("### Individual predictor effect (permutation analysis)")
            st.caption(
                "The app shuffles one predictor at a time in the historical test sequences and measures "
                "how much MAE changes. A larger positive increase suggests the model relied more on that "
                "variable in this test period. This is model sensitivity, not proof of causation; a zero or "
                "negative change means the test data did not show a clear useful contribution."
            )
            st.dataframe(result["feature_effects"], hide_index=True, use_container_width=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=evaluation["Month"], y=evaluation["Actual_kWh"],
                                 mode="lines+markers", name="Actual kWh"))
        fig.add_trace(go.Scatter(x=evaluation["Month"], y=evaluation["Predicted_kWh"],
                                 mode="lines+markers", name="Predicted kWh"))
        fig.update_layout(title="Actual vs. Predicted — Historical Test Period",
                          xaxis_title="Month", yaxis_title="Consumption (kWh)",
                          template="plotly_white", height=410,
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Future monthly forecast")
        display_forecast = forecast.copy()
        display_forecast["Month"] = pd.to_datetime(display_forecast["Month"]).dt.strftime("%B %Y")
        st.dataframe(display_forecast, use_container_width=True)
        if result.get("projected_predictors") is not None and not result["projected_predictors"].empty:
            st.markdown("#### Projected operational variables used by the LSTM")
            st.caption(
                "These are estimated inputs, not actual 2026 operating records. "
                "The same-month projected values are supplied directly to the kWh prediction."
            )
            projected_display = result["projected_predictors"].copy()
            projected_display["Month"] = pd.to_datetime(projected_display["Month"]).dt.strftime("%B %Y")
            st.dataframe(projected_display, use_container_width=True)
            if result.get("projection_methods"):
                method_rows = pd.DataFrame([
                    {"Variable": name, "Projection method": method}
                    for name, method in result["projection_methods"].items()
                ])
                st.dataframe(method_rows, hide_index=True, use_container_width=True)

        future_fig = go.Figure()
        future_fig.add_trace(go.Scatter(x=data["Month"], y=data["Consumption_kWh"],
                                        mode="lines+markers", name="Historical kWh"))
        future_fig.add_trace(go.Scatter(x=forecast["Month"], y=forecast["Forecast_kWh"],
                                        mode="lines+markers", name="Forecast kWh",
                                        line=dict(dash="dash")))
        future_fig.update_layout(title="Historical Consumption and Future Forecast",
                                 xaxis_title="Month", yaxis_title="Consumption (kWh)",
                                 template="plotly_white", height=430,
                                 legend=dict(orientation="h", y=1.12))
        st.plotly_chart(future_fig, use_container_width=True)

        st.download_button(
            "Download forecast (CSV)",
            forecast.to_csv(index=False).encode("utf-8"),
            "lstm_monthly_forecast.csv",
            "text/csv",
        )
        st.download_button(
            "Download test results (CSV)",
            evaluation.to_csv(index=False).encode("utf-8"),
            "lstm_test_results.csv",
            "text/csv",
        )
        metrics_table = pd.DataFrame(
            [{"Metric": key, "Value": value} for key, value in result["metrics"].items()]
        )
        st.download_button(
            "Download evaluation metrics (CSV)",
            metrics_table.to_csv(index=False).encode("utf-8"),
            "lstm_evaluation_metrics.csv",
            "text/csv",
        )

        comparison_result = st.session_state.get("comparison_result")
        if comparison_result is not None:
            st.markdown("---")
            st.markdown("### Prediction vs. uploaded actual consumption")
            st.caption(
                "For this comparison, the model was trained using ALL records in the Main Dataset. "
                "The separately uploaded actual data was not used for training. The comparison period "
                "can be any consecutive period after the last training month; it is not fixed to 2026."
            )
            cm = comparison_result["metrics"]
            mcols = st.columns(4)
            mcols[0].metric("MAE", f"{cm['MAE']:,.2f} kWh")
            mcols[1].metric("NMAE", "N/A" if np.isnan(cm["NMAE"]) else f"{cm['NMAE']:.2f}%")
            mcols[2].metric("NRMSE", "N/A" if np.isnan(cm["NRMSE"]) else f"{cm['NRMSE']:.2f}%")
            mcols[3].metric("MAPE", "N/A" if np.isnan(cm["MAPE"]) else f"{cm['MAPE']:.2f}%")
            comparison = comparison_result["data"].copy()
            shown = comparison.copy()
            shown["Month"] = pd.to_datetime(shown["Month"]).dt.strftime("%B %Y")
            st.dataframe(shown, use_container_width=True)
            comparison_fig = go.Figure()
            comparison_fig.add_trace(go.Scatter(x=comparison["Month"], y=comparison["Actual_kWh"],
                                                mode="lines+markers", name="Actual kWh"))
            comparison_fig.add_trace(go.Scatter(x=comparison["Month"], y=comparison["Predicted_kWh"],
                                                mode="lines+markers", name="Predicted kWh"))
            comparison_fig.update_layout(title="Predicted vs. Actual — Uploaded Comparison Period",
                                         xaxis_title="Month", yaxis_title="Consumption (kWh)",
                                         template="plotly_white", height=410,
                                         legend=dict(orientation="h", y=1.12))
            st.plotly_chart(comparison_fig, use_container_width=True)
            st.download_button(
                "Download actual vs. predicted comparison (CSV)",
                comparison.to_csv(index=False).encode("utf-8"),
                "lstm_actual_vs_predicted_comparison.csv", "text/csv",
            )


# ----------------------------- USER GUIDE -----------------------------
elif page == "How to Use":
    header("User Guide", "Prepare your monthly records and run an LSTM forecast.")
    st.markdown("""
    ### Recommended dataset structure
    Use one row per month. Recommended columns include:
    - `Year` and `Month` (or one date column such as `2022-01`)
    - Electricity consumption in kWh (required target)
    - Total manpower
    - Production volume (kg)
    - LPG consumption (kg)
    - Operating time (hours)
    - Non-operating time (hours)
    - Diesel consumption
    - Peak demand (kW), if available

    The app accepts one or multiple CSV, XLSX, and XLS files. Every worksheet in each Excel workbook is read.
    If a file is named `2024.xlsx` or a worksheet is named `2025`, that year can be inferred for month-name-only rows.
    For other layouts, provide explicit Month and Year columns. There is no hard-coded maximum year.

    ### Important preparation checks
    1. Use one record per month.
    2. Keep the records chronological or provide clear Month and Year columns.
    3. Check that kWh values are numeric and nonnegative.
    4. Check for missing months, duplicate months, and inconsistent units.
    5. Select only predictors with enough reliable historical observations.

    ### Forecasting assumptions
    The historical test uses chronological one-step-ahead predictions. For future forecasting, the app
    projects each selected operational variable from its historical monthly pattern. When a matching month
    from the previous year exists, that value is used as a seasonal-naive projection. These projected values
    are passed directly into the LSTM for the same month's kWh prediction. They are estimates, not actuals.
    """)


# ----------------------------- ABOUT -----------------------------
elif page == "About":
    header("About Load Forecast Studio", "LSTM edition for monthly electricity consumption forecasting.")
    st.markdown("""
    ### Purpose
    This application prepares monthly electricity and operational data, trains a Long Short-Term Memory
    (LSTM) model, evaluates historical predictions, and generates future monthly kWh estimates.

    ### Forecasting target
    The target variable is monthly electricity consumption in kWh. Peak demand in kW, electricity cost,
    manpower, production, operating hours, and fuel consumption are separate variables and are not
    interchangeable with the kWh target.

    ### Responsible use
    Forecasts are estimates and should be interpreted with the selected test period, data quality,
    operational assumptions, and limitations in mind. Do not upload confidential information unless
    you are authorized to use it.
    """)
    st.caption("Load Forecast Studio — LSTM Edition")
