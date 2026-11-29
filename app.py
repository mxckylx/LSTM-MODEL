
import re
import warnings
from calendar import month_name

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="Load Forecast Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_VERSION = "4.0"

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
    --teal-light: #E6F5F3;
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
    border-right: 0;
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

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #A9BDCF !important;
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

.info-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.info-card .card-label {
    color: #64748B;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 9px;
}

.info-card .card-value {
    color: #10243A;
    font-size: 25px;
    font-weight: 800;
}

.info-card .card-note {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 5px;
}

.upload-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 20px;
    min-height: 150px;
}

.upload-card h3 {
    color: #10243A;
    font-size: 17px;
    margin-bottom: 5px;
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

.metric-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 15px;
    padding: 19px 20px;
    min-height: 120px;
}

.metric-card .metric-label {
    color: #64748B;
    font-size: 12px;
    font-weight: 600;
}

.metric-card .metric-value {
    color: #10243A;
    font-size: 25px;
    font-weight: 800;
    margin-top: 7px;
}

.metric-card .metric-description {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 5px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 17px;
}

div[data-testid="stMetric"] label {
    color: #64748B;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #CBD5E1;
    border-radius: 13px;
    padding: 12px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}

div[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

.stAlert {
    border-radius: 12px;
}

hr {
    border-color: #E2E8F0;
    margin-top: 25px;
    margin-bottom: 25px;
}

.small-muted {
    color: #64748B;
    font-size: 12px;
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
            frame = pd.read_csv(uploaded)

            has_year = any(
                "year" in str(c).lower()
                for c in frame.columns
            )

            if file_year and not has_year:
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

                frame = sheet_df.copy()

                sheet_match = re.fullmatch(
                    r"(19\d{2}|20\d{2}|21\d{2})",
                    str(sheet).strip()
                )

                sheet_year = (
                    int(sheet_match.group(1))
                    if sheet_match else None
                )

                has_year = any(
                    "year" in str(c).lower()
                    for c in frame.columns
                )

                if not has_year:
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

    combined = clean_columns(combined)

    for col in combined.columns:
        if "year" in str(col).lower():
            combined[col] = combined[col].replace(
                r"^\s*$", np.nan, regex=True
            ).ffill()

    return combined


# =========================================================
# 4. DATA VALIDATION
# =========================================================

def find_year_columns(columns):
    matches = []

    for col in columns:
        normalized = re.sub(
            r"[^a-z0-9]", "", str(col).lower()
        )

        if normalized in {"year", "yyyy", "yearvalue"}:
            matches.append(col)

    return matches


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

    parsed = []

    for value in values:
        if pd.isna(value):
            parsed.append(pd.NaT)
            continue

        if isinstance(value, pd.Timestamp):
            parsed.append(pd.Period(value, freq="M"))
            continue

        text = str(value).strip()

        token = re.sub(
            r"[^a-z]", "", text.lower()
        )

        if token in MONTH_LOOKUP:
            parsed.append(pd.NaT)
            continue

        dt = pd.to_datetime(text, errors="coerce")

        parsed.append(
            pd.Period(dt, freq="M")
            if not pd.isna(dt) else pd.NaT
        )

    result = pd.PeriodIndex(parsed, freq="M")

    if result.isna().any():
        raise ValueError(
            "Month values must include a year. "
            "Use dates such as 2024-01 or provide a Year column."
        )

    return result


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
        main, month_col, year_col
    )

    target = numeric_clean(main[target_col])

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

    if data["Consumption_kWh"].isna().any():
        raise ValueError(
            "The selected kWh column contains blank or invalid values."
        )

    if (data["Consumption_kWh"] < 0).any():
        raise ValueError(
            "Negative kWh values were detected."
        )

    if extra_df is not None:
        extra = clean_columns(extra_df)

        selected = list(extra_selected_columns or [])

        missing = [
            c for c in selected
            if c not in extra.columns
        ]

        if missing:
            raise ValueError(
                f"Additional columns not found: {missing}"
            )

        if extra_month_col:
            extra_periods = parse_months(
                extra,
                extra_month_col,
                extra_year_col
            )

            extra = extra[selected].copy()

            extra["_MonthKey"] = extra_periods.astype(str)
            data["_MonthKey"] = periods.astype(str)

            if extra["_MonthKey"].duplicated().any():
                raise ValueError(
                    "Additional Variables contains duplicate months."
                )

            data = data.merge(
                extra,
                on="_MonthKey",
                how="left",
                validate="one_to_one"
            )

            data.drop(
                columns="_MonthKey",
                inplace=True
            )

        else:
            if len(extra) != len(data):
                raise ValueError(
                    "Without a Month/date column, both files must "
                    "contain the same number of rows."
                )

            for col in selected:
                data[col] = extra[col].to_numpy()

    data = data.sort_values("Month").reset_index(drop=True)

    if data["Month"].duplicated().any():
        raise ValueError(
            "Duplicate monthly records detected."
        )

    return data


# =========================================================
# 6. LSTM MODEL
# =========================================================

def metric_values(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    nonzero = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
        if nonzero.any()
        else np.nan
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape)
    }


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

    if split <= lookback + 5:
        raise ValueError(
            "Not enough training records for these settings."
        )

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

    # Future scenario: keep operational variables
    # at their latest available values.
    sequence_history = x_scaled.copy()
    future_predictions = []

    last_date = pd.Timestamp(
        work["Month"].iloc[-1]
    )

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
                [[next_scaled]]
            )[0, 0]
        )

        next_row = sequence_history[-1].copy()
        next_row[0] = next_scaled

        sequence_history = np.vstack([
            sequence_history,
            next_row
        ])

        future_predictions.append(
            max(0, next_kwh)
        )

    forecast = pd.DataFrame({
        "Month": future_months,
        "Forecast_kWh": future_predictions
    })

    return model, metrics, evaluation, forecast


# =========================================================
# 7. SESSION STATE
# =========================================================

defaults = {
    "main_df": None,
    "extra_df": None,
    "prepared_df": None,
    "evaluation_result": None,
    "forecast_result": None,
    "last_preparation_signature": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_extra_selection(columns, value):
    for column in columns:
        st.session_state[f"extra_{column}"] = value


# =========================================================
# 8. SIDEBAR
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
            "How to Use",
            "About"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:12px;color:#A9BDCF;line-height:1.8;">
            MONTHLY ELECTRICITY FORECASTING<br>
            <b style="color:white;">Version 4.0</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 9. HOME DASHBOARD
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
                "3 Metrics",
                "MAE, RMSE, and MAPE"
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
            info_card(
                "PREDICTORS",
                str(len([
                    c for c in prepared.columns
                    if c not in ["Month", "Consumption_kWh"]
                    and numeric_clean(prepared[c]).notna().any()
                ])),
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
            c for c in columns
            if "month" in c.lower()
            or "date" in c.lower()
        ]

        year_candidates = find_year_columns(columns)

        target_candidates = [
            c for c in columns
            if "kwh" in c.lower()
            or "consumption" in c.lower()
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
                st.selectbox(
                    "Separate Year column",
                    ["Not required / inferred from date"],
                    disabled=True,
                    key="no_main_year"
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

        # Additional variables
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
                if "month" in col.lower()
                or "date" in col.lower()
            ]

            extra_year_candidates = find_year_columns(
                extra_cols
            )

            excluded = set(
                extra_month_candidates + extra_year_candidates
            )

            excluded.update([
                col for col in extra_cols
                if str(col).startswith("_Source_")
                or str(col).strip().lower() in {
                    "unnamed: 0",
                    "index"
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
            "Validate the monthly records before model training."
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
# 10. FORECAST AND EVALUATION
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

    section_title(
        "Dataset information",
        "The model will use the prepared monthly records below."
    )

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
        "Choose the operational variables that will be used as LSTM inputs."
    )

    selected_features = []

    if possible_features:

        s1, s2, s3 = st.columns([1, 1, 2])

        with s1:
            st.button(
                "Select all",
                key="select_all_predictors",
                on_click=set_extra_selection,
                args=([], True)
            )

        with s2:
            st.button(
                "Clear all",
                key="clear_all_predictors",
                on_click=set_extra_selection,
                args=([], False)
            )

        # Use separate predictor callback to avoid changing
        # the additional-variable checkbox state.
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

        if selected_features:
            st.caption(
                "Selected: " + ", ".join(selected_features)
            )
        else:
            st.caption(
                "No additional predictors selected. "
                "Historical kWh will be used."
            )

    else:
        st.info(
            "No numeric operational predictors available. "
            "The model will use historical kWh only."
        )

    st.markdown("---")

    section_title(
        "02 / Model configuration",
        "Adjust the LSTM training and forecasting settings."
    )

    a, b, c = st.columns(3)

    with a:
        lookback = st.number_input(
            "Lookback window (months)",
            min_value=2,
            max_value=24,
            value=12,
            step=1
        )

    with b:
        max_test = max(
            1,
            len(data) - int(lookback) - 6
        )

        default_test = min(6, max_test)

        test_size = st.number_input(
            "Test period (months)",
            min_value=1,
            max_value=max_test,
            value=default_test,
            step=1
        )

    with c:
        horizon = st.selectbox(
            "Forecast horizon",
            [1, 2, 3, 6, 9, 12],
            index=5
        )

    d, e, f = st.columns(3)

    with d:
        epochs = st.number_input(
            "Maximum epochs",
            min_value=10,
            max_value=300,
            value=100,
            step=10
        )

    with e:
        units = st.selectbox(
            "LSTM units",
            [16, 24, 32, 48, 64],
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
            if len(data) <= int(lookback) + int(test_size) + 5:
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

            st.success(
                "Model training and forecast generation completed."
            )

        except Exception as exc:
            st.error(
                f"Forecasting failed: {exc}"
            )

    result = st.session_state.evaluation_result
    forecast = st.session_state.forecast_result

    if result is not None and forecast is not None:

        st.markdown("---")

        section_title(
            "03 / Model performance",
            "Evaluation results for the selected historical test period."
        )

        metrics = result["metrics"]

        m1, m2, m3 = st.columns(3)

        with m1:
            metric_card(
                "MAE",
                f"{metrics['MAE']:,.2f} kWh",
                "Mean Absolute Error"
            )

        with m2:
            metric_card(
                "RMSE",
                f"{metrics['RMSE']:,.2f} kWh",
                "Root Mean Squared Error"
            )

        with m3:
            metric_card(
                "MAPE",
                (
                    "N/A"
                    if np.isnan(metrics["MAPE"])
                    else f"{metrics['MAPE']:.2f}%"
                ),
                "Mean Absolute Percentage Error"
            )

        with st.expander(
            "How to interpret the evaluation metrics"
        ):

            st.markdown("""
            **MAE — Mean Absolute Error**

            The average absolute difference between actual and
            predicted electricity consumption. It is expressed
            in kWh. Lower values indicate better performance.

            **RMSE — Root Mean Squared Error**

            Measures prediction error while giving greater weight
            to larger errors. It is also expressed in kWh.
            Lower values indicate better performance.

            **MAPE — Mean Absolute Percentage Error**

            Measures the average absolute percentage error.
            It is not defined when actual consumption is zero.

            The metrics describe the selected historical test period.
            They do not guarantee future accuracy.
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
            legend=dict(
                orientation="h",
                y=1.12
            ),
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
            legend=dict(
                orientation="h",
                y=1.12
            ),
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
                forecast.to_csv(
                    index=False
                ).encode("utf-8"),
                "lstm_monthly_forecast.csv",
                "text/csv",
                use_container_width=True
            )

        with d2:
            st.download_button(
                "Download test results CSV",
                evaluation.to_csv(
                    index=False
                ).encode("utf-8"),
                "lstm_test_results.csv",
                "text/csv",
                use_container_width=True
            )


# =========================================================
# 11. HOW TO USE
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
    Select only the additional variables you want to include
    in the prepared dataset. You can select all, select a few,
    or clear the selection.
    """)

    section_title("Step 4 / Configure the LSTM")

    st.markdown("""
    Open Forecast & Evaluation. Choose the predictors, lookback
    period, test period, forecast horizon, and LSTM settings.
    """)

    section_title("Step 5 / Review and download results")

    st.markdown("""
    Review MAE, RMSE, MAPE, historical test results, and future
    monthly forecasts. Download the CSV files when needed.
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
# 12. ABOUT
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
    The application reports three evaluation metrics:

    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    - Mean Absolute Percentage Error (MAPE)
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
