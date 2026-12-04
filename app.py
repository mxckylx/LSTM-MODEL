
import re
import warnings
from calendar import month_name

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scipy.stats import ttest_ind
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="Load Forecast Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_VERSION = "5.1"
SIGNIFICANCE_LEVEL = 0.05
ACCEPTABLE_ERROR = 5.0
RANDOM_SEED = 42

MONTH_LOOKUP = {
    m.lower(): i
    for i, m in enumerate(month_name) if m
}
MONTH_LOOKUP.update({
    m[:3].lower(): i
    for i, m in enumerate(month_name) if m
})


# =========================================================
# 1. CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #10243A;
    --navy2: #193B55;
    --teal: #0D9488;
    --bg: #F4F7FA;
    --text: #1E293B;
    --muted: #64748B;
    --border: #E2E8F0;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: var(--navy);
}

[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 7px 4px;
    font-size: 14px;
}

[data-testid="stSidebar"] hr {
    border-color: #35506A;
}

.hero {
    background: linear-gradient(120deg, #10243A 0%, #1B4965 100%);
    padding: 34px 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(16,36,58,.12);
}

.hero .eyebrow {
    color: #8DD8D0;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero h1 {
    color: white;
    font-size: 31px;
    line-height: 1.25;
    font-weight: 800;
    margin: 0 0 10px 0;
}

.hero p {
    color: #D5E4EF;
    font-size: 15px;
    margin: 0;
}

.section-heading {
    font-size: 19px;
    font-weight: 700;
    color: #10243A;
    margin: 18px 0 5px 0;
}

.section-subtitle {
    color: #64748B;
    font-size: 13px;
    margin-bottom: 16px;
}

.info-card, .metric-card, .upload-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.info-card .card-label,
.metric-card .metric-label {
    color: #64748B;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 9px;
}

.info-card .card-value,
.metric-card .metric-value {
    color: #10243A;
    font-size: 25px;
    font-weight: 800;
}

.info-card .card-note,
.metric-card .metric-description {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 5px;
}

.upload-card {
    min-height: 145px;
}

.upload-card h3 {
    color: #10243A;
    font-size: 17px;
}

.upload-card p {
    color: #64748B;
    font-size: 12px;
}

.step-label {
    display: inline-block;
    background: #E6F5F3;
    color: #0D9488;
    font-size: 11px;
    font-weight: 700;
    padding: 5px 9px;
    border-radius: 20px;
    margin-bottom: 12px;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #CBD5E1;
    border-radius: 13px;
    padding: 12px;
}

div[data-testid="stDataFrame"],
div[data-testid="stExpander"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: #E2E8F0;
    margin-top: 25px;
    margin-bottom: 25px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. UI HELPERS
# =========================================================

def header(title, subtitle, eyebrow="LOAD FORECAST STUDIO"):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title, subtitle=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f'<div class="section-subtitle">{subtitle}</div>',
            unsafe_allow_html=True
        )


def info_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
            <div class="card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, description):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 3. FILE READING
# =========================================================

def clean_columns(df):
    result = df.copy()
    result.columns = [str(c).strip() for c in result.columns]
    return result


def find_year_columns(columns):
    matches = []

    for col in columns:
        normalized = re.sub(
            r"[^a-z0-9]", "", str(col).lower()
        )
        if normalized in {"year", "yyyy", "yearvalue"}:
            matches.append(col)

    return matches


def has_embedded_year(series):
    """Check whether date values already contain a year."""
    values = series.dropna().astype(str).str.strip()

    if values.empty:
        return False

    parsed = pd.to_datetime(values, errors="coerce")

    return bool(parsed.notna().all())


def read_files(files):
    if not files:
        return None

    if not isinstance(files, (list, tuple)):
        files = [files]

    frames = []

    for uploaded in files:
        filename = uploaded.name

        file_year_match = re.search(
            r"(?<!\d)(19\d{2}|20\d{2}|21\d{2})(?!\d)",
            filename
        )

        file_year = (
            int(file_year_match.group(1))
            if file_year_match else None
        )

        if filename.lower().endswith(".csv"):
            frame = clean_columns(pd.read_csv(uploaded))

            date_candidates = [
                c for c in frame.columns
                if "month" in c.lower() or "date" in c.lower()
            ]

            year_candidates = find_year_columns(frame.columns)

            # Only infer a year if the date column has no year
            if (
                file_year
                and not year_candidates
                and not (
                    date_candidates
                    and has_embedded_year(frame[date_candidates[0]])
                )
            ):
                frame["Year"] = file_year

            frame["_Source_File"] = filename
            frames.append(frame)

        elif filename.lower().endswith((".xlsx", ".xls")):
            sheets = pd.read_excel(
                uploaded,
                sheet_name=None
            )

            for sheet, sheet_df in sheets.items():
                if sheet_df.empty:
                    continue

                frame = clean_columns(sheet_df)

                sheet_match = re.fullmatch(
                    r"(19\d{2}|20\d{2}|21\d{2})",
                    str(sheet).strip()
                )

                sheet_year = (
                    int(sheet_match.group(1))
                    if sheet_match else None
                )

                date_candidates = [
                    c for c in frame.columns
                    if "month" in c.lower() or "date" in c.lower()
                ]

                year_candidates = find_year_columns(frame.columns)

                if (
                    not year_candidates
                    and not (
                        date_candidates
                        and has_embedded_year(frame[date_candidates[0]])
                    )
                ):
                    inferred_year = sheet_year or file_year

                    if inferred_year:
                        frame["Year"] = inferred_year

                frame["_Source_File"] = filename
                frame["_Source_Sheet"] = str(sheet)

                frames.append(frame)

        else:
            raise ValueError(
                f"Unsupported file format: {filename}"
            )

    if not frames:
        raise ValueError("No readable rows found.")

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    return clean_columns(combined)


# =========================================================
# 4. DATA VALIDATION AND DATE PARSING
# =========================================================

def numeric_clean(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    values = series.astype(str).str.strip()

    values = values.replace({
        "": np.nan,
        "nan": np.nan,
        "None": np.nan,
        "-": np.nan
    })

    values = values.str.replace(",", "", regex=False)
    values = values.str.replace(r"[₱$]", "", regex=True)
    values = values.str.replace(
        r"^\((.*)\)$", r"-\1", regex=True
    )

    return pd.to_numeric(values, errors="coerce")


def month_number(value):
    if pd.isna(value):
        return np.nan

    if isinstance(value, (pd.Timestamp,)):
        return value.month

    token = str(value).strip().lower()
    clean = re.sub(r"[^a-z]", "", token)

    if clean in MONTH_LOOKUP:
        return MONTH_LOOKUP[clean]

    try:
        number = int(float(token))
        if 1 <= number <= 12:
            return number
    except Exception:
        pass

    parsed = pd.to_datetime(token, errors="coerce")

    if not pd.isna(parsed):
        return parsed.month

    return np.nan


def parse_months(df, month_col, year_col=None):
    values = df[month_col]

    # First priority: date values that already contain a year.
    parsed_dates = pd.to_datetime(
        values,
        errors="coerce"
    )

    if parsed_dates.notna().all():
        return pd.PeriodIndex(
            parsed_dates.dt.to_period("M"),
            freq="M"
        )

    # Second priority: Month names/numbers + separate Year.
    if year_col and year_col in df.columns:
        months = values.map(month_number)
        years = numeric_clean(df[year_col])

        if months.isna().any() or years.isna().any():
            raise ValueError(
                "Some Month or Year values are invalid."
            )

        if not years.mod(1).eq(0).all():
            raise ValueError(
                "Year values must be whole numbers."
            )

        if not months.between(1, 12).all():
            raise ValueError(
                "Month values must be between 1 and 12."
            )

        return pd.PeriodIndex(
            [
                f"{int(y):04d}-{int(m):02d}"
                for y, m in zip(years, months)
            ],
            freq="M"
        )

    raise ValueError(
        "Month values must include a year. "
        "Use dates such as 2024-01 or provide a separate Year column."
    )


def duplicate_month_message(periods):
    series = pd.Series(periods.astype(str))
    duplicates = series[series.duplicated(keep=False)].unique()

    examples = ", ".join(duplicates[:10])

    return (
        f"Duplicate monthly records detected: {examples}. "
        "Check whether multiple files or sheets contain overlapping months."
    )


# =========================================================
# 5. PREPARE DATASET
# =========================================================

def prepare_dataset(
    main_df,
    month_col,
    target_col,
    year_col=None,
    extra_df=None,
    extra_month_col=None,
    extra_year_col=None,
    extra_selected_columns=None
):
    main = clean_columns(main_df)

    periods = parse_months(
        main,
        month_col,
        year_col
    )

    if periods.duplicated().any():
        raise ValueError(duplicate_month_message(periods))

    target = numeric_clean(main[target_col])

    if target.isna().any():
        raise ValueError(
            "The selected kWh column contains blank or invalid values."
        )

    if (target < 0).any():
        raise ValueError(
            "Negative kWh values were detected."
        )

    data = pd.DataFrame({
        "Month": periods.to_timestamp(),
        "Consumption_kWh": target.to_numpy()
    })

    excluded = {
        month_col,
        target_col,
        "_Source_File",
        "_Source_Sheet"
    }

    if year_col:
        excluded.add(year_col)

    for col in main.columns:
        if col not in excluded and col not in data.columns:
            data[col] = main[col].to_numpy()

    if extra_df is not None:
        extra = clean_columns(extra_df)

        selected = list(extra_selected_columns or [])

        missing_columns = [
            c for c in selected if c not in extra.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Additional columns not found: {missing_columns}"
            )

        if extra_month_col:
            extra_periods = parse_months(
                extra,
                extra_month_col,
                extra_year_col
            )

            if extra_periods.duplicated().any():
                raise ValueError(
                    "Additional Variables contains duplicate months. "
                    + duplicate_month_message(extra_periods)
                )

            extra_selected = extra[selected].copy()
            extra_selected["_MonthKey"] = extra_periods.astype(str)

            data["_MonthKey"] = periods.astype(str)

            data = data.merge(
                extra_selected,
                on="_MonthKey",
                how="left",
                validate="one_to_one"
            )

            data.drop(columns="_MonthKey", inplace=True)

        else:
            if len(extra) != len(data):
                raise ValueError(
                    "Without a Month/date column, both datasets "
                    "must contain the same number of rows."
                )

            for col in selected:
                data[col] = extra[col].to_numpy()

    data = data.sort_values("Month").reset_index(drop=True)

    if data["Month"].duplicated().any():
        duplicate_dates = data.loc[
            data["Month"].duplicated(keep=False),
            "Month"
        ].dt.strftime("%Y-%m").unique()

        raise ValueError(
            "Duplicate months after merging: "
            + ", ".join(duplicate_dates[:10])
        )

    return data


# =========================================================
# 6. DESCRIPTIVE STATISTICS AND ACCURACY METRICS
# =========================================================

def descriptive_statistics(data):
    numeric_columns = [
        col for col in data.columns
        if col != "Month"
        and pd.api.types.is_numeric_dtype(
            numeric_clean(data[col])
        )
    ]

    rows = []

    for col in numeric_columns:
        values = numeric_clean(data[col]).dropna()

        if len(values) == 0:
            continue

        rows.append({
            "Variable": col,
            "Count": len(values),
            "Mean": values.mean(),
            "Standard Deviation": values.std(ddof=1)
        })

    return pd.DataFrame(rows)


def metric_values(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(actual) == 0:
        raise ValueError("No observations available for evaluation.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual or predicted values contain invalid numbers.")

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    value_range = np.max(actual) - np.min(actual)

    if value_range == 0:
        nmae = np.nan
        nrmse = np.nan
    else:
        nmae = (mae / value_range) * 100
        nrmse = (rmse / value_range) * 100

    nonzero = actual != 0

    if nonzero.any():
        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": float(mae),
        "NMAE": float(nmae),
        "RMSE": float(rmse),
        "NRMSE": float(nrmse),
        "MAPE": float(mape)
    }


def threshold_status(value):
    if pd.isna(value):
        return "Cannot be evaluated"

    if value <= ACCEPTABLE_ERROR:
        return "Within acceptable threshold"

    return "Above acceptable threshold"


# =========================================================
# 7. LSTM MODEL
# =========================================================

def make_sequences(features, target_scaled, lookback, start, end):
    X, y, positions = [], [], []

    for pos in range(max(lookback, start), end):
        X.append(features[pos - lookback:pos])
        y.append(target_scaled[pos, 0])
        positions.append(pos)

    return (
        np.asarray(X),
        np.asarray(y),
        np.asarray(positions)
    )


def train_lstm(
    data,
    selected_features,
    lookback,
    test_size,
    epochs,
    units,
    dropout,
    horizon
):
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            LSTM, Dense, Dropout, Input
        )
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.optimizers import Adam

        # Make TensorFlow/Keras training reproducible across reruns.
        tf.keras.utils.set_random_seed(RANDOM_SEED)

        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            # Some TensorFlow versions/devices may not support every
            # deterministic operation. The fixed seed is still applied.
            pass

    except Exception as exc:
        raise RuntimeError(
            "TensorFlow could not be loaded. "
            "Check your requirements.txt."
        ) from exc

    target_col = "Consumption_kWh"
    feature_cols = [target_col] + selected_features

    work = data[["Month"] + feature_cols].copy()

    for col in feature_cols:
        work[col] = numeric_clean(work[col])

    n = len(work)
    split = n - int(test_size)

    if split <= lookback + 4:
        raise ValueError(
            "Not enough training records for the selected lookback and test settings."
        )

    # Impute predictors using training information only.
    for col in selected_features:
        work[col] = work[col].ffill()

        median_value = work.loc[:split - 1, col].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Predictor '{col}' has no usable training values."
            )

        work[col] = work[col].fillna(median_value)

    if work[target_col].isna().any():
        raise ValueError(
            "The kWh target contains missing values."
        )

    raw_x = work[feature_cols].to_numpy(dtype=float)
    raw_y = work[[target_col]].to_numpy(dtype=float)

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    # Fit scalers on training data only.
    x_scaler.fit(raw_x[:split])
    y_scaler.fit(raw_y[:split])

    x_scaled = x_scaler.transform(raw_x)
    y_scaled = y_scaler.transform(raw_y)

    X_train, y_train, _ = make_sequences(
        x_scaled,
        y_scaled,
        lookback,
        lookback,
        split
    )

    X_test, _, test_positions = make_sequences(
        x_scaled,
        y_scaled,
        lookback,
        split,
        n
    )

    if len(X_train) < 5 or len(X_test) == 0:
        raise ValueError(
            "Too few usable training or testing sequences."
        )

    # Clear previous Keras state and reset the seed immediately before
    # creating the model, so each identical Train click starts the same way.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    model = Sequential([
        Input(shape=(lookback, len(feature_cols))),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        LSTM(max(8, units // 2)),
        Dropout(dropout),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse"
    )

    fit_args = {
        "epochs": int(epochs),
        "batch_size": min(8, len(X_train)),
        "verbose": 0,
        "shuffle": False
    }

    if len(X_train) >= 12:
        fit_args["validation_split"] = 0.15
        fit_args["callbacks"] = [
            EarlyStopping(
                monitor="val_loss",
                patience=12,
                restore_best_weights=True
            )
        ]

    model.fit(X_train, y_train, **fit_args)

    test_scaled_pred = model.predict(
        X_test,
        verbose=0
    )

    test_pred = y_scaler.inverse_transform(
        test_scaled_pred
    ).ravel()

    test_actual = work[target_col].to_numpy()[
        test_positions
    ]

    metrics = metric_values(
        test_actual,
        test_pred
    )

    evaluation = pd.DataFrame({
        "Month": work["Month"].iloc[
            test_positions
        ].to_numpy(),
        "Actual_kWh": test_actual,
        "Predicted_kWh": test_pred,
        "Absolute_Error_kWh": np.abs(
            test_actual - test_pred
        )
    })

    # Future forecast scenario:
    # selected predictors remain at their latest known values.
    sequence_history = x_scaled.copy()
    future_predictions = []

    last_date = pd.Timestamp(work["Month"].iloc[-1])

    future_months = pd.date_range(
        last_date + pd.offsets.MonthBegin(1),
        periods=int(horizon),
        freq="MS"
    )

    for _ in range(int(horizon)):
        seq = sequence_history[-lookback:].reshape(
            1,
            lookback,
            len(feature_cols)
        )

        next_scaled = float(
            model.predict(seq, verbose=0)[0, 0]
        )

        next_kwh = float(
            y_scaler.inverse_transform(
                np.array([[next_scaled]])
            )[0, 0]
        )

        # Convert the last feature row back to original units.
        next_row_raw = x_scaler.inverse_transform(
            sequence_history[-1].reshape(1, -1)
        )[0]

        # Replace the target using the predicted kWh value.
        next_row_raw[0] = next_kwh

        # Re-scale the complete row using the feature scaler.
        next_row = x_scaler.transform(
            next_row_raw.reshape(1, -1)
        )[0]

        sequence_history = np.vstack([
            sequence_history,
            next_row
        ])

        future_predictions.append(max(0, next_kwh))

    forecast = pd.DataFrame({
        "Month": future_months,
        "Forecast_kWh": future_predictions
    })

    return model, metrics, evaluation, forecast


# =========================================================
# 8. XGBOOST RESULTS AND INDEPENDENT TWO-SAMPLE T-TEST
# =========================================================

def prepare_xgboost_results(uploaded_file):
    if uploaded_file is None:
        return None

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    df = clean_columns(df)

    # Required columns:
    # Month, Actual_kWh, Predicted_kWh
    required = [
        "Month",
        "Actual_kWh",
        "Predicted_kWh"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "XGBoost results must contain these columns: "
            "Month, Actual_kWh, Predicted_kWh. "
            f"Missing: {missing}"
        )

    df["Month"] = pd.to_datetime(
        df["Month"],
        errors="coerce"
    )

    df["Actual_kWh"] = numeric_clean(df["Actual_kWh"])
    df["Predicted_kWh"] = numeric_clean(df["Predicted_kWh"])

    if df[required].isna().any().any():
        raise ValueError(
            "XGBoost results contain invalid or missing values."
        )

    if df["Month"].dt.to_period("M").duplicated().any():
        raise ValueError(
            "XGBoost results contain duplicate months."
        )

    df["Absolute_Error_kWh"] = np.abs(
        df["Actual_kWh"] - df["Predicted_kWh"]
    )

    return df


def independent_t_test(lstm_errors, xgb_errors):
    lstm_errors = np.asarray(lstm_errors, dtype=float)
    xgb_errors = np.asarray(xgb_errors, dtype=float)

    lstm_errors = lstm_errors[np.isfinite(lstm_errors)]
    xgb_errors = xgb_errors[np.isfinite(xgb_errors)]

    if len(lstm_errors) < 2 or len(xgb_errors) < 2:
        raise ValueError(
            "At least two error observations per model are required."
        )

    test_result = ttest_ind(
        lstm_errors,
        xgb_errors,
        equal_var=False,
        alternative="two-sided"
    )

    t_stat = float(test_result.statistic)
    p_value = float(test_result.pvalue)

    if p_value < SIGNIFICANCE_LEVEL:
        decision = "Reject the null hypothesis"
        interpretation = (
            "There is a statistically significant difference "
            "between the mean forecasting errors of the two models."
        )
    else:
        decision = "Fail to reject the null hypothesis"
        interpretation = (
            "There is insufficient evidence of a statistically "
            "significant difference between the mean forecasting errors."
        )

    result = pd.DataFrame([
        {
            "Model": "LSTM",
            "Number of observations": len(lstm_errors),
            "Mean Absolute Error": np.mean(lstm_errors),
            "Standard Deviation": np.std(lstm_errors, ddof=1)
        },
        {
            "Model": "XGBoost",
            "Number of observations": len(xgb_errors),
            "Mean Absolute Error": np.mean(xgb_errors),
            "Standard Deviation": np.std(xgb_errors, ddof=1)
        }
    ])

    test_summary = {
        "t_statistic": t_stat,
        "p_value": p_value,
        "decision": decision,
        "interpretation": interpretation
    }

    return result, test_summary


# =========================================================
# 9. SESSION STATE
# =========================================================

defaults = {
    "main_df": None,
    "extra_df": None,
    "prepared_df": None,
    "evaluation_result": None,
    "forecast_result": None,
    "xgb_result": None,
    "comparison_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_extra_selection(columns, value):
    for column in columns:
        st.session_state[f"extra_{column}"] = value


def set_predictor_selection(columns, value):
    for column in columns:
        st.session_state[f"predictor_{column}"] = value


# =========================================================
# 10. SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 0 18px 0;">
            <div style="font-size:25px;font-weight:800;">
                📈 Load Forecast Studio
            </div>
            <div style="color:#A9BDCF;font-size:13px;">
                LSTM Edition
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Home",
            "Forecast & Evaluation",
            "Model Comparison",
            "How to Use",
            "About"
        ]
    )

    st.markdown("---")

    st.markdown(
        f"""
        <div style="font-size:12px;color:#A9BDCF;line-height:1.8;">
            MONTHLY ELECTRICITY FORECASTING<br>
            <b style="color:white;">Version {APP_VERSION}</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 11. HOME DASHBOARD
# =========================================================

if page == "Home":

    header(
        "Your electricity forecasting workspace.",
        "Upload monthly records, prepare your dataset, and generate an LSTM-based forecast.",
        "WELCOME TO LOAD FORECAST STUDIO"
    )

    prepared = st.session_state.prepared_df

    if prepared is None:
        st.info(
            "Start by uploading your main electricity dataset. "
            "Additional operational variables are optional."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            info_card(
                "FORECAST TARGET",
                "kWh",
                "Monthly electricity consumption"
            )

        with c2:
            info_card(
                "MODEL",
                "LSTM",
                "Long Short-Term Memory"
            )

        with c3:
            info_card(
                "EVALUATION",
                "5 Metrics",
                "MAE, NMAE, RMSE, NRMSE, MAPE"
            )

    else:
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            info_card(
                "MONTHLY RECORDS",
                f"{len(prepared):,}",
                "Prepared observations"
            )

        with c2:
            info_card(
                "FIRST RECORD",
                prepared["Month"].min().strftime("%b %Y"),
                "Start of data coverage"
            )

        with c3:
            info_card(
                "LATEST RECORD",
                prepared["Month"].max().strftime("%b %Y"),
                "End of data coverage"
            )

        with c4:
            predictor_count = len([
                col for col in prepared.columns
                if col not in ["Month", "Consumption_kWh"]
                and numeric_clean(prepared[col]).notna().any()
            ])

            info_card(
                "PREDICTORS",
                str(predictor_count),
                "Numeric additional variables"
            )

    st.markdown("---")

    section_title(
        "01 / Upload your datasets",
        "Choose the main electricity records and optional operational data."
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(
            """
            <div class="upload-card">
                <div class="step-label">REQUIRED</div>
                <h3>⚡ Main dataset</h3>
                <p>Monthly electricity consumption and other available records.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        main_files = st.file_uploader(
            "Upload main CSV or Excel files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="main_upload"
        )

    with right:
        st.markdown(
            """
            <div class="upload-card">
                <div class="step-label">OPTIONAL</div>
                <h3>📊 Additional variables</h3>
                <p>Operational records such as manpower, production, or fuel consumption.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        extra_files = st.file_uploader(
            "Upload additional CSV or Excel files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="extra_upload"
        )

    if main_files:
        try:
            st.session_state.main_df = clean_columns(
                read_files(main_files)
            )
            st.success(
                f"Main dataset loaded: "
                f"{len(st.session_state.main_df):,} rows."
            )
        except Exception as exc:
            st.error(f"Main dataset error: {exc}")
            st.session_state.main_df = None

    if extra_files:
        try:
            st.session_state.extra_df = clean_columns(
                read_files(extra_files)
            )
            st.success(
                f"Additional dataset loaded: "
                f"{len(st.session_state.extra_df):,} rows."
            )
        except Exception as exc:
            st.error(f"Additional dataset error: {exc}")
            st.session_state.extra_df = None

    main_df = st.session_state.main_df

    if main_df is not None:

        st.markdown("---")

        section_title(
            "02 / Configure the main dataset",
            "Identify the date, year, and electricity consumption columns."
        )

        with st.expander(
            "Preview uploaded main dataset",
            expanded=False
        ):
            st.dataframe(
                main_df,
                use_container_width=True,
                height=260
            )

        columns = list(main_df.columns)

        month_candidates = [
            col for col in columns
            if "month" in col.lower() or "date" in col.lower()
        ]

        year_candidates = find_year_columns(columns)

        target_candidates = [
            col for col in columns
            if "kwh" in col.lower() or "consumption" in col.lower()
        ]

        a, b, c = st.columns(3)

        with a:
            month_col = st.selectbox(
                "Month / Date column",
                columns,
                index=(
                    columns.index(month_candidates[0])
                    if month_candidates else 0
                ),
                key="main_month_column"
            )

        with b:
            if year_candidates:
                year_col = st.selectbox(
                    "Separate Year column",
                    year_candidates,
                    key="main_year_column"
                )
            else:
                year_col = None
                st.caption(
                    "No separate Year column detected. "
                    "The date column must contain the year."
                )

        with c:
            default_target = (
                target_candidates[0]
                if target_candidates else columns[-1]
            )

            target_col = st.selectbox(
                "Electricity consumption target",
                columns,
                index=columns.index(default_target),
                key="main_target_column"
            )

        extra_df = st.session_state.extra_df

        extra_month_col = None
        extra_year_col = None
        selected_extra = []

        if extra_df is not None:

            st.markdown("---")

            section_title(
                "03 / Choose additional variables",
                "Only selected variables will be added to the prepared dataset."
            )

            with st.expander(
                "Preview additional dataset",
                expanded=False
            ):
                st.dataframe(
                    extra_df,
                    use_container_width=True,
                    height=240
                )

            extra_cols = list(extra_df.columns)

            extra_month_candidates = [
                col for col in extra_cols
                if "month" in col.lower() or "date" in col.lower()
            ]

            extra_year_candidates = find_year_columns(extra_cols)

            excluded = set(
                extra_month_candidates + extra_year_candidates
            )

            excluded.update([
                col for col in extra_cols
                if str(col).startswith("_Source_")
                or str(col).strip().lower() in {
                    "unnamed: 0", "index"
                }
            ])

            candidates = [
                col for col in extra_cols
                if col not in excluded
                and numeric_clean(extra_df[col]).notna().any()
            ]

            if candidates:

                for col in candidates:
                    key = f"extra_{col}"

                    if key not in st.session_state:
                        st.session_state[key] = True

                select_col, clear_col, count_col = st.columns(
                    [1, 1, 2]
                )

                with select_col:
                    st.button(
                        "Select all",
                        key="select_all_extra",
                        on_click=set_extra_selection,
                        args=(candidates, True)
                    )

                with clear_col:
                    st.button(
                        "Clear all",
                        key="clear_all_extra",
                        on_click=set_extra_selection,
                        args=(candidates, False)
                    )

                checklist = st.columns(2)

                for i, col in enumerate(candidates):
                    with checklist[i % 2]:
                        checked = st.checkbox(
                            str(col),
                            key=f"extra_{col}"
                        )

                    if checked:
                        selected_extra.append(col)

                with count_col:
                    st.metric(
                        "Selected variables",
                        f"{len(selected_extra)} / {len(candidates)}"
                    )

            else:
                st.info(
                    "No numeric additional variables were detected."
                )

            if extra_month_candidates:

                e1, e2 = st.columns(2)

                with e1:
                    extra_month_col = st.selectbox(
                        "Additional Month / Date column",
                        extra_month_candidates,
                        key="additional_month_column"
                    )

                with e2:
                    if extra_year_candidates:
                        extra_year_col = st.selectbox(
                            "Additional Year column",
                            extra_year_candidates,
                            key="additional_year_column"
                        )
                    else:
                        extra_year_col = None
                        st.caption(
                            "No separate Year column detected."
                        )

            else:
                st.warning(
                    "No Month/date column detected. "
                    "Rows will be matched by row order."
                )

        st.markdown("---")

        section_title(
            "04 / Prepare your dataset",
            "Validate monthly records before model training."
        )

        if st.button(
            "Prepare Dataset",
            type="primary",
            use_container_width=True
        ):

            try:
                prepared = prepare_dataset(
                    main_df,
                    month_col,
                    target_col,
                    year_col,
                    extra_df,
                    extra_month_col,
                    extra_year_col,
                    selected_extra
                )

                st.session_state.prepared_df = prepared
                st.session_state.evaluation_result = None
                st.session_state.forecast_result = None
                st.session_state.comparison_result = None

                st.success(
                    "Your dataset is ready for forecasting."
                )

            except Exception as exc:
                st.session_state.prepared_df = None
                st.error(
                    f"Dataset preparation failed: {exc}"
                )

    prepared = st.session_state.prepared_df

    if prepared is not None:

        st.markdown("---")

        section_title(
            "Dataset overview",
            "Review the prepared records before proceeding."
        )

        a, b, c = st.columns(3)

        with a:
            info_card(
                "TOTAL RECORDS",
                f"{len(prepared):,}",
                "Monthly observations"
            )

        with b:
            info_card(
                "START",
                prepared["Month"].min().strftime("%B %Y"),
                "First available month"
            )

        with c:
            info_card(
                "END",
                prepared["Month"].max().strftime("%B %Y"),
                "Last available month"
            )

        expected = pd.date_range(
            prepared["Month"].min(),
            prepared["Month"].max(),
            freq="MS"
        )

        missing = expected.difference(
            pd.DatetimeIndex(prepared["Month"])
        )

        if len(missing):
            st.warning(
                "Missing months detected: "
                + ", ".join(
                    x.strftime("%b %Y")
                    for x in missing
                )
            )
        else:
            st.success(
                "All months in the covered period are present."
            )

        st.subheader("Descriptive statistics")

        descriptive = descriptive_statistics(prepared)

        st.dataframe(
            descriptive,
            use_container_width=True
        )

        with st.expander(
            "View prepared dataset",
            expanded=False
        ):
            st.dataframe(
                prepared,
                use_container_width=True
            )

        st.download_button(
            "Download prepared dataset",
            prepared.to_csv(index=False).encode("utf-8"),
            "prepared_monthly_dataset.csv",
            "text/csv"
        )

        st.info(
            "Your dataset is ready. Open Forecast & Evaluation "
            "to configure and train the LSTM model."
        )


# =========================================================
# 12. FORECAST AND EVALUATION
# =========================================================

elif page == "Forecast & Evaluation":

    header(
        "Forecast and evaluate your model.",
        "Configure predictors, train the LSTM model, and inspect the results.",
        "MODEL WORKSPACE"
    )

    data = st.session_state.prepared_df

    if data is None:
        st.warning(
            "No prepared dataset found. Go to Home and prepare your data first."
        )
        st.stop()

    a, b, c = st.columns(3)

    with a:
        info_card(
            "RECORDS",
            str(len(data)),
            "Monthly observations"
        )

    with b:
        info_card(
            "TARGET",
            "kWh",
            "Consumption_kWh"
        )

    with c:
        info_card(
            "LATEST DATA",
            data["Month"].max().strftime("%b %Y"),
            "Last observed month"
        )

    st.markdown("---")

    possible_features = [
        col for col in data.columns
        if col not in [
            "Month",
            "Consumption_kWh",
            "_Source_File",
            "_Source_Sheet"
        ]
        and numeric_clean(data[col]).notna().any()
    ]

    section_title(
        "01 / Predictor selection",
        "Choose operational variables to use as LSTM inputs."
    )

    selected_features = []

    if possible_features:

        s1, s2, s3 = st.columns([1, 1, 2])

        with s1:
            st.button(
                "Select all",
                key="select_all_predictors",
                on_click=set_predictor_selection,
                args=(possible_features, True)
            )

        with s2:
            st.button(
                "Clear all",
                key="clear_all_predictors",
                on_click=set_predictor_selection,
                args=(possible_features, False)
            )

        predictor_columns = st.columns(3)

        for i, feature in enumerate(possible_features):

            key = f"predictor_{feature}"

            if key not in st.session_state:
                st.session_state[key] = False

            with predictor_columns[i % 3]:
                checked = st.checkbox(
                    str(feature),
                    key=key
                )

            if checked:
                selected_features.append(feature)

        with s3:
            st.metric(
                "Selected predictors",
                f"{len(selected_features)} / {len(possible_features)}"
            )

    else:
        st.info(
            "No numeric operational predictors available. "
            "The model will use historical kWh only."
        )

    st.markdown("---")

    section_title(
        "02 / Model configuration",
        "The available settings are based on your uploaded dataset."
    )

    n_records = len(data)

    # Dynamic lookback limit based on available observations.
    max_lookback = max(2, n_records - 7)

    default_lookback = min(12, max_lookback)

    a, b, c = st.columns(3)

    with a:
        lookback = st.number_input(
            "Lookback window (months)",
            min_value=2,
            max_value=max_lookback,
            value=default_lookback,
            step=1
        )

    with b:
        max_test = n_records - int(lookback) - 5

        if max_test < 1:
            st.error(
                "Not enough observations for the selected lookback."
            )
            st.stop()

        default_test = min(6, max_test)

        test_size = st.number_input(
            "Test period (months)",
            min_value=1,
            max_value=max_test,
            value=default_test,
            step=1
        )

    with c:
        horizon = st.number_input(
            "Forecast horizon (months)",
            min_value=1,
            value=12,
            step=1
        )

    d, e, f = st.columns(3)

    with d:
        epochs = st.number_input(
            "Maximum epochs",
            min_value=10,
            max_value=500,
            value=100,
            step=10
        )

    with e:
        units = st.selectbox(
            "LSTM units",
            [16, 24, 32, 48, 64, 96, 128],
            index=3
        )

    with f:
        dropout = st.slider(
            "Dropout rate",
            min_value=0.0,
            max_value=0.5,
            value=0.10,
            step=0.05
        )

    with st.expander("Forecasting assumptions"):
        st.markdown("""
        **Historical evaluation**

        The model generates one-step-ahead predictions for the
        selected test period. Each test month uses the preceding
        observed monthly records.

        **Future forecasting**

        Selected operational predictors are held at their latest
        observed values. The future forecast therefore represents
        a baseline scenario, not a prediction of future operational
        activity.
        """)

    st.markdown("---")

    if st.button(
        "Train LSTM and Generate Forecast",
        type="primary",
        use_container_width=True
    ):

        try:
            if len(data) <= int(lookback) + int(test_size) + 4:
                raise ValueError(
                    "Not enough records for the selected settings. "
                    "Reduce the lookback or test period."
                )

            with st.spinner(
                "Training the LSTM model. Please wait..."
            ):

                model, metrics, evaluation, forecast = train_lstm(
                    data,
                    selected_features,
                    int(lookback),
                    int(test_size),
                    int(epochs),
                    int(units),
                    float(dropout),
                    int(horizon)
                )

            st.session_state.evaluation_result = {
                "metrics": metrics,
                "evaluation": evaluation,
                "features": selected_features,
                "lookback": int(lookback),
                "test_size": int(test_size)
            }

            st.session_state.forecast_result = forecast
            st.session_state.comparison_result = None

            st.success(
                "Model training and forecast generation completed."
            )

        except Exception as exc:
            st.error(f"Forecasting failed: {exc}")

    result = st.session_state.evaluation_result
    forecast = st.session_state.forecast_result

    if result is not None and forecast is not None:

        st.markdown("---")

        section_title(
            "03 / Model performance",
            "Five forecasting accuracy metrics for the historical test period."
        )

        metrics = result["metrics"]

        metric_columns = st.columns(5)

        metric_info = [
            ("MAE", metrics["MAE"], "kWh"),
            ("NMAE", metrics["NMAE"], "%"),
            ("RMSE", metrics["RMSE"], "kWh"),
            ("NRMSE", metrics["NRMSE"], "%"),
            ("MAPE", metrics["MAPE"], "%")
        ]

        for col, (name, value, unit) in zip(
            metric_columns,
            metric_info
        ):
            with col:
                display_value = (
                    "N/A" if pd.isna(value)
                    else f"{value:,.2f} {unit}"
                )

                metric_card(
                    name,
                    display_value,
                    "Forecasting accuracy metric"
                )

        st.markdown("#### 5% acceptable error threshold")

        threshold_rows = []

        for name in ["NMAE", "NRMSE", "MAPE"]:
            value = metrics[name]

            threshold_rows.append({
                "Metric": name,
                "Result (%)": value,
                "Acceptable Threshold (%)": ACCEPTABLE_ERROR,
                "Assessment": threshold_status(value)
            })

        st.dataframe(
            pd.DataFrame(threshold_rows),
            use_container_width=True
        )

        st.caption(
            "The 5% threshold is applied to percentage-based error metrics. "
            "MAE and RMSE are expressed in kWh."
        )

        with st.expander(
            "How to interpret the evaluation metrics"
        ):
            st.markdown("""
            **MAE — Mean Absolute Error**

            Average absolute difference between actual and predicted
            electricity consumption, expressed in kWh.

            **NMAE — Normalized Mean Absolute Error**

            MAE divided by the range of actual test values, multiplied
            by 100.

            **RMSE — Root Mean Square Error**

            Square root of the average squared forecasting errors,
            expressed in kWh.

            **NRMSE — Normalized Root Mean Square Error**

            RMSE divided by the range of actual test values, multiplied
            by 100.

            **MAPE — Mean Absolute Percentage Error**

            Average absolute percentage difference between actual
            and predicted values. Zero actual values are excluded
            from the calculation.
            """)

        st.markdown("---")

        section_title(
            "04 / Historical test results",
            "Compare actual monthly consumption with model predictions."
        )

        evaluation = result["evaluation"].copy()

        display_eval = evaluation.copy()
        display_eval["Month"] = pd.to_datetime(
            display_eval["Month"]
        ).dt.strftime("%B %Y")

        st.dataframe(
            display_eval,
            use_container_width=True
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=evaluation["Month"],
            y=evaluation["Actual_kWh"],
            mode="lines+markers",
            name="Actual kWh",
            line=dict(width=3)
        ))

        fig.add_trace(go.Scatter(
            x=evaluation["Month"],
            y=evaluation["Predicted_kWh"],
            mode="lines+markers",
            name="Predicted kWh",
            line=dict(width=3, dash="dash")
        ))

        fig.update_layout(
            title="Actual vs. Predicted Consumption",
            xaxis_title="Month",
            yaxis_title="Electricity Consumption (kWh)",
            template="plotly_white",
            height=430,
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=20, r=20, t=65, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("---")

        section_title(
            "05 / Future monthly forecast",
            "Projected electricity consumption for the selected forecast horizon."
        )

        display_forecast = forecast.copy()

        display_forecast["Month"] = pd.to_datetime(
            display_forecast["Month"]
        ).dt.strftime("%B %Y")

        st.dataframe(
            display_forecast,
            use_container_width=True
        )

        future_fig = go.Figure()

        future_fig.add_trace(go.Scatter(
            x=data["Month"],
            y=data["Consumption_kWh"],
            mode="lines+markers",
            name="Historical Consumption",
            line=dict(width=3)
        ))

        future_fig.add_trace(go.Scatter(
            x=forecast["Month"],
            y=forecast["Forecast_kWh"],
            mode="lines+markers",
            name="Future Forecast",
            line=dict(width=3, dash="dash")
        ))

        future_fig.update_layout(
            title="Historical Consumption and Future Forecast",
            xaxis_title="Month",
            yaxis_title="Electricity Consumption (kWh)",
            template="plotly_white",
            height=450,
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=20, r=20, t=65, b=20)
        )

        st.plotly_chart(
            future_fig,
            use_container_width=True
        )

        st.markdown("---")

        section_title(
            "06 / Export results",
            "Download your model outputs for further analysis."
        )

        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
                "Download forecast CSV",
                forecast.to_csv(index=False).encode("utf-8"),
                "lstm_monthly_forecast.csv",
                "text/csv",
                use_container_width=True
            )

        with d2:
            st.download_button(
                "Download test results CSV",
                evaluation.to_csv(index=False).encode("utf-8"),
                "lstm_test_results.csv",
                "text/csv",
                use_container_width=True
            )


# =========================================================
# 13. MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    header(
        "Compare LSTM and XGBoost performance.",
        "Upload the XGBoost test results to compare forecasting errors.",
        "STATISTICAL ANALYSIS"
    )

    lstm_result = st.session_state.evaluation_result

    if lstm_result is None:
        st.warning(
            "Train the LSTM model first in Forecast & Evaluation."
        )
        st.stop()

    lstm_eval = lstm_result["evaluation"].copy()

    section_title(
        "01 / LSTM test results",
        "These are the test results generated by this application."
    )

    st.dataframe(
        lstm_eval,
        use_container_width=True
    )

    st.markdown("---")

    section_title(
        "02 / Upload XGBoost test results",
        "Use the same test months used by the LSTM model."
    )

    st.info(
        "Required columns: Month, Actual_kWh, Predicted_kWh. "
        "The application will calculate the XGBoost absolute errors."
    )

    xgb_file = st.file_uploader(
        "Upload XGBoost test results (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        key="xgb_results_upload"
    )

    if xgb_file is not None:
        try:
            xgb_df = prepare_xgboost_results(xgb_file)
            st.session_state.xgb_result = xgb_df

            st.success(
                f"XGBoost results loaded: {len(xgb_df)} observations."
            )

        except Exception as exc:
            st.session_state.xgb_result = None
            st.error(f"XGBoost file error: {exc}")

    xgb_df = st.session_state.xgb_result

    if xgb_df is not None:

        st.markdown("---")

        # Align test observations by month.
        lstm_compare = lstm_eval.copy()
        xgb_compare = xgb_df.copy()

        lstm_compare["Month"] = pd.to_datetime(
            lstm_compare["Month"]
        ).dt.to_period("M")

        xgb_compare["Month"] = pd.to_datetime(
            xgb_compare["Month"]
        ).dt.to_period("M")

        common_months = sorted(
            set(lstm_compare["Month"])
            .intersection(set(xgb_compare["Month"]))
        )

        if len(common_months) < 2:
            st.error(
                "At least two matching test months are required "
                "for statistical comparison."
            )
            st.stop()

        lstm_aligned = lstm_compare[
            lstm_compare["Month"].isin(common_months)
        ].sort_values("Month")

        xgb_aligned = xgb_compare[
            xgb_compare["Month"].isin(common_months)
        ].sort_values("Month")

        # Ensure actual consumption values are consistent for each month.
        merged_actuals = lstm_aligned[
            ["Month", "Actual_kWh"]
        ].merge(
            xgb_aligned[["Month", "Actual_kWh"]],
            on="Month",
            suffixes=("_LSTM", "_XGB")
        )

        if not np.allclose(
            merged_actuals["Actual_kWh_LSTM"],
            merged_actuals["Actual_kWh_XGB"],
            rtol=1e-5,
            atol=1e-5
        ):
            st.error(
                "The actual kWh values do not match between the LSTM "
                "and XGBoost files. Use the same actual test data."
            )
            st.stop()

        lstm_errors = lstm_aligned[
            "Absolute_Error_kWh"
        ].to_numpy()

        xgb_errors = xgb_aligned[
            "Absolute_Error_kWh"
        ].to_numpy()

        lstm_actual = lstm_aligned["Actual_kWh"].to_numpy()
        lstm_predicted = lstm_aligned["Predicted_kWh"].to_numpy()

        xgb_actual = xgb_aligned["Actual_kWh"].to_numpy()
        xgb_predicted = xgb_aligned["Predicted_kWh"].to_numpy()

        lstm_metrics = metric_values(
            lstm_actual,
            lstm_predicted
        )

        xgb_metrics = metric_values(
            xgb_actual,
            xgb_predicted
        )

        section_title(
            "03 / Forecasting accuracy comparison",
            f"Both models are evaluated using {len(common_months)} matching test months."
        )

        comparison_metrics = pd.DataFrame([
            {"Model": "LSTM", **lstm_metrics},
            {"Model": "XGBoost", **xgb_metrics}
        ])

        st.dataframe(
            comparison_metrics,
            use_container_width=True
        )

        st.markdown("---")

        section_title(
            "04 / Descriptive statistics of forecasting errors",
            "Mean and sample standard deviation of absolute errors."
        )

        descriptive_errors = pd.DataFrame([
            {
                "Model": "LSTM",
                "Number of observations": len(lstm_errors),
                "Mean Absolute Error": np.mean(lstm_errors),
                "Standard Deviation": np.std(lstm_errors, ddof=1)
            },
            {
                "Model": "XGBoost",
                "Number of observations": len(xgb_errors),
                "Mean Absolute Error": np.mean(xgb_errors),
                "Standard Deviation": np.std(xgb_errors, ddof=1)
            }
        ])

        st.dataframe(
            descriptive_errors,
            use_container_width=True
        )

        st.markdown("---")

        section_title(
            "05 / Independent Two-Sample t-Test",
            "Two-tailed test using a 0.05 level of significance."
        )

        try:
            descriptive_test, test_summary = independent_t_test(
                lstm_errors,
                xgb_errors
            )

            st.dataframe(
                descriptive_test,
                use_container_width=True
            )

            t1, t2 = st.columns(2)

            with t1:
                st.metric(
                    "t-statistic",
                    f"{test_summary['t_statistic']:.4f}"
                )

            with t2:
                st.metric(
                    "p-value",
                    f"{test_summary['p_value']:.6f}"
                )

            st.write(
                f"**Significance level:** {SIGNIFICANCE_LEVEL}"
            )

            st.write(
                f"**Decision:** {test_summary['decision']}"
            )

            st.info(test_summary["interpretation"])

            st.caption(
                "The application uses Welch's independent two-sample "
                "t-test, which does not assume equal population variances."
            )

            st.session_state.comparison_result = {
                "metrics": comparison_metrics,
                "descriptive": descriptive_test,
                "t_test": test_summary
            }

        except Exception as exc:
            st.error(
                f"Statistical test could not be completed: {exc}"
            )

        st.markdown("---")

        section_title(
            "06 / Export comparison results",
            "Download the model comparison and statistical results."
        )

        st.download_button(
            "Download model comparison CSV",
            comparison_metrics.to_csv(index=False).encode("utf-8"),
            "lstm_xgboost_metrics_comparison.csv",
            "text/csv",
            use_container_width=True
        )

        st.download_button(
            "Download descriptive statistics CSV",
            descriptive_errors.to_csv(index=False).encode("utf-8"),
            "forecasting_error_descriptive_statistics.csv",
            "text/csv",
            use_container_width=True
        )


# =========================================================
# 14. HOW TO USE
# =========================================================

elif page == "How to Use":

    header(
        "A simple guide to using the application.",
        "Follow the steps below to prepare your data and generate a forecast.",
        "USER GUIDE"
    )

    section_title("Step 1 / Upload your data")

    st.markdown("""
    Upload your main electricity dataset. It must contain
    monthly kWh consumption.

    You may also upload another workbook containing additional
    operational variables.
    """)

    section_title("Step 2 / Select the required columns")

    st.markdown("""
    Identify the Month or Date column, the Year column if needed,
    and the electricity consumption target column.
    """)

    section_title("Step 3 / Choose additional variables")

    st.markdown("""
    Select the operational variables you want to include in the
    prepared dataset. You can select all, select a few, or clear
    the selection.
    """)

    section_title("Step 4 / Configure the LSTM")

    st.markdown("""
    Open Forecast & Evaluation. Choose the predictors, lookback
    period, test period, forecast horizon, and LSTM settings.
    """)

    section_title("Step 5 / Review model performance")

    st.markdown("""
    Review MAE, NMAE, RMSE, NRMSE, and MAPE. The percentage-based
    metrics are also assessed against the 5% research-defined
    acceptable error threshold.
    """)

    section_title("Step 6 / Compare LSTM and XGBoost")

    st.markdown("""
    Open Model Comparison and upload the XGBoost test results.
    The file must contain Month, Actual_kWh, and Predicted_kWh.
    Use the same test months and actual consumption values for
    both models.
    """)

    section_title("Step 7 / Review and download results")

    st.markdown("""
    Review the descriptive statistics and Independent Two-Sample
    t-Test results. Download the generated CSV outputs when needed.
    """)

    st.markdown("---")

    section_title("Recommended dataset columns")

    st.markdown("""
    - Month and Year, or one date column
    - Electricity consumption in kWh
    - Manpower
    - Production volume
    - LPG consumption
    - Operating time
    - Non-operating time
    - Diesel consumption
    - Peak demand in kW, if available

    These are examples only. The application does not require
    every operational variable.
    """)


# =========================================================
# 15. ABOUT
# =========================================================

elif page == "About":

    header(
        "About Load Forecast Studio.",
        "A monthly electricity consumption forecasting application using LSTM.",
        "ABOUT THE APPLICATION"
    )

    section_title("Application purpose")

    st.markdown("""
    Load Forecast Studio prepares monthly electricity and
    operational records, trains a Long Short-Term Memory
    (LSTM) model, evaluates historical predictions, and
    generates future monthly electricity consumption estimates.
    """)

    section_title("Forecasting target")

    st.markdown("""
    The primary forecasting target is monthly electricity
    consumption measured in kilowatt-hours (kWh).

    Peak demand measured in kilowatts (kW), manpower,
    production, operating hours, and fuel consumption are
    separate variables. They are not interchangeable with
    the kWh forecasting target.
    """)

    section_title("Model evaluation")

    st.markdown("""
    The application reports five forecasting accuracy metrics:

    - Mean Absolute Error (MAE)
    - Normalized Mean Absolute Error (NMAE)
    - Root Mean Square Error (RMSE)
    - Normalized Root Mean Square Error (NRMSE)
    - Mean Absolute Percentage Error (MAPE)

    Percentage-based error metrics are assessed against a
    5% acceptable error threshold.

    LSTM and XGBoost forecasting errors can be compared using
    an Independent Two-Sample t-Test at a 0.05 significance level.
    """)

    section_title("Responsible use")

    st.markdown("""
    Forecasts are estimates. Their accuracy depends on the
    historical dataset, selected predictors, model settings,
    and forecasting assumptions.

    Future operational predictors are held at their latest
    known values in the baseline forecast scenario.
    """)

    st.markdown("---")

    st.caption(
        f"Load Forecast Studio | LSTM Edition | Version {APP_VERSION}"
    )
