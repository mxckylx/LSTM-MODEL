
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
    page_title="Load Forecast Studio | LSTM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_VERSION = "3.0"
MONTH_LOOKUP = {
    m.lower(): i
    for i, m in enumerate(month_name) if m
}
MONTH_LOOKUP.update({
    m[:3].lower(): i
    for i, m in enumerate(month_name) if m
})


# =========================================================
# DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f7fa;
}

[data-testid="stSidebar"] {
    background: #10243a;
}

[data-testid="stSidebar"] * {
    color: #f4f7fb !important;
}

.hero {
    background: linear-gradient(115deg,#10243a,#1b4965);
    padding: 28px 32px;
    border-radius: 17px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 29px;
    margin: 0 0 7px 0;
}

.hero p {
    color: #d7e5ef;
    margin: 0;
    font-size: 14px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border: 1px solid #e5eaf0;
    border-radius: 12px;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 600;
}

h2, h3 {
    color: #10243a;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA READING
# =========================================================

def clean_columns(df):
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def read_files(files):
    if not files:
        return None

    if not isinstance(files, (list, tuple)):
        files = [files]

    frames = []

    for uploaded in files:
        filename = uploaded.name
        lower_name = filename.lower()

        filename_match = re.search(
            r"(?<!\d)(19\d{2}|20\d{2}|21\d{2})(?!\d)",
            filename
        )

        filename_year = (
            int(filename_match.group(1))
            if filename_match else None
        )

        if lower_name.endswith(".csv"):
            frame = pd.read_csv(uploaded)

            if filename_year and not any(
                "year" in str(c).lower() for c in frame.columns
            ):
                frame["Year"] = filename_year

            frame["_Source_File"] = filename
            frames.append(frame)

        elif lower_name.endswith((".xlsx", ".xls")):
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
                    inferred_year = sheet_year or filename_year
                    if inferred_year:
                        frame["Year"] = inferred_year

                frame["_Source_File"] = filename
                frame["_Source_Sheet"] = str(sheet)

                frames.append(frame)

        else:
            raise ValueError(
                f"Unsupported file type: {filename}"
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
# DATE AND NUMBER HELPERS
# =========================================================

def find_year_columns(columns):
    result = []

    for col in columns:
        normalized = re.sub(
            r"[^a-z0-9]", "", str(col).lower()
        )

        if normalized in {"year", "yyyy", "yearvalue"}:
            result.append(col)

    return result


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
    token_clean = re.sub(r"[^a-z]", "", token)

    if token_clean in MONTH_LOOKUP:
        return MONTH_LOOKUP[token_clean]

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
                "Some Month or Year entries are invalid."
            )

        if not years.mod(1).eq(0).all():
            raise ValueError(
                "Year values must be whole years."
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

        token = str(value).strip()
        token_clean = re.sub(
            r"[^a-z]", "", token.lower()
        )

        if token_clean in MONTH_LOOKUP:
            parsed.append(pd.NaT)
            continue

        dt = pd.to_datetime(token, errors="coerce")

        if pd.isna(dt):
            parsed.append(pd.NaT)
        else:
            parsed.append(pd.Period(dt, freq="M"))

    result = pd.PeriodIndex(parsed, freq="M")

    if result.isna().any():
        raise ValueError(
            "Month values must contain a year. "
            "Use dates such as 2024-01 or add a Year column."
        )

    return result


# =========================================================
# DATASET PREPARATION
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
            "The selected kWh column has blank or invalid values."
        )

    if (data["Consumption_kWh"] < 0).any():
        raise ValueError(
            "Negative kWh values were found."
        )

    if extra_df is not None:
        extra = clean_columns(extra_df)

        selected = list(extra_selected_columns or [])

        missing = [
            c for c in selected if c not in extra.columns
        ]

        if missing:
            raise ValueError(
                f"Selected additional columns not found: {missing}"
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
                    "have the same number of rows."
                )

            for col in selected:
                data[col] = extra[col].to_numpy()

    data = data.sort_values("Month").reset_index(drop=True)

    if data["Month"].duplicated().any():
        raise ValueError(
            "Duplicate monthly records were detected."
        )

    return data


# =========================================================
# MODEL HELPERS
# =========================================================

def metric_values(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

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
            "Install a compatible TensorFlow version."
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
            "Not enough training records. Reduce lookback/test size "
            "or upload more monthly records."
        )

    # Impute predictors using training data only.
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
        x_scaled, y_scaled, lookback, lookback, split
    )

    X_test, _, test_positions = make_sequences(
        x_scaled, y_scaled, lookback, split, n
    )

    if len(X_train) < 5 or len(X_test) == 0:
        raise ValueError(
            "Too few training or testing sequences."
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

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        )
    ]

    fit_args = {
        "epochs": int(epochs),
        "batch_size": min(8, len(X_train)),
        "verbose": 0,
        "shuffle": False
    }

    if len(X_train) >= 12:
        fit_args["validation_split"] = 0.15
        fit_args["callbacks"] = callbacks

    model.fit(X_train, y_train, **fit_args)

    test_scaled_pred = model.predict(
        X_test, verbose=0
    )

    test_pred = y_scaler.inverse_transform(
        test_scaled_pred
    ).ravel()

    test_actual = work[target_col].to_numpy()[
        test_positions
    ]

    metrics = metric_values(
        test_actual, test_pred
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

    # Future scenario:
    # selected predictors remain at their latest known values.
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
            1, lookback, len(feature_cols)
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
# SESSION STATE
# =========================================================

defaults = {
    "main_df": None,
    "extra_df": None,
    "prepared_df": None,
    "evaluation_result": None,
    "forecast_result": None,
    "selected_extra_columns": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_extra_selection(columns, value):
    for col in columns:
        st.session_state[f"extra_{col}"] = value


# =========================================================
# HEADER
# =========================================================

def header(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 📈 Load Forecast Studio")
    st.caption("LSTM Edition")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Forecast & Evaluation",
            "How to Use",
            "About"
        ]
    )

    st.markdown("---")
    st.caption("Monthly electricity consumption forecasting")
    st.caption(f"Version {APP_VERSION}")


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    header(
        "Understand your electricity consumption.",
        "Prepare monthly electricity records and generate an LSTM forecast."
    )

    st.write(
        "Upload your main dataset containing monthly kWh. "
        "You may also upload a separate file containing operational variables. "
        "The forecasting target is always monthly kWh."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("### 1. Main dataset")

        main_files = st.file_uploader(
            "Upload CSV or Excel files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="main_upload"
        )

    with right:
        st.markdown("### 2. Additional variables")

        extra_files = st.file_uploader(
            "Upload optional additional-variable files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="extra_upload"
        )

    if main_files:
        try:
            st.session_state.main_df = clean_columns(
                read_files(main_files)
            )

            st.success("Main dataset loaded successfully.")

        except Exception as exc:
            st.error(f"Main dataset error: {exc}")
            st.session_state.main_df = None

    if extra_files:
        try:
            st.session_state.extra_df = clean_columns(
                read_files(extra_files)
            )

            st.success(
                "Additional-variable dataset loaded successfully."
            )

        except Exception as exc:
            st.error(f"Additional dataset error: {exc}")
            st.session_state.extra_df = None

    main_df = st.session_state.main_df

    if main_df is not None:

        st.markdown("### Main dataset preview")
        st.dataframe(
            main_df,
            use_container_width=True,
            height=300
        )

        columns = list(main_df.columns)

        month_candidates = [
            c for c in columns
            if "month" in c.lower() or "date" in c.lower()
        ]

        year_candidates = find_year_columns(columns)

        target_candidates = [
            c for c in columns
            if "kwh" in c.lower()
            or "consumption" in c.lower()
        ]

        c1, c2, c3 = st.columns(3)

        with c1:
            month_col = st.selectbox(
                "Month/date column",
                columns,
                index=(
                    columns.index(month_candidates[0])
                    if month_candidates else 0
                ),
                key="main_month_column"
            )

        with c2:
            if year_candidates:
                year_col = st.selectbox(
                    "Year column (if needed)",
                    year_candidates,
                    key="main_year_column"
                )
            else:
                year_col = None
                st.caption("No separate Year column detected.")

        with c3:
            target_default = (
                target_candidates[0]
                if target_candidates else columns[-1]
            )

            target_col = st.selectbox(
                "Electricity consumption (kWh)",
                columns,
                index=columns.index(target_default),
                key="main_target_column"
            )

        # Optional additional dataset
        extra_df = st.session_state.extra_df

        extra_month_col = None
        extra_year_col = None
        selected_extra_columns = []

        if extra_df is not None:

            st.markdown("---")
            st.markdown("### Additional variables preview")

            st.dataframe(
                extra_df,
                use_container_width=True,
                height=280
            )

            extra_cols = list(extra_df.columns)

            extra_month_candidates = [
                c for c in extra_cols
                if "month" in c.lower()
                or "date" in c.lower()
            ]

            extra_year_candidates = find_year_columns(
                extra_cols
            )

            excluded = set(
                extra_month_candidates + extra_year_candidates
            )

            excluded.update([
                c for c in extra_cols
                if str(c).startswith("_Source_")
                or str(c).strip().lower() in {
                    "unnamed: 0", "index"
                }
            ])

            variable_candidates = [
                c for c in extra_cols
                if c not in excluded
                and numeric_clean(extra_df[c]).notna().any()
            ]

            st.markdown(
                "#### Select additional variables to include"
            )

            st.caption(
                "Only checked variables will be merged into the "
                "prepared dataset."
            )

            if variable_candidates:

                for col in variable_candidates:
                    state_key = f"extra_{col}"

                    if state_key not in st.session_state:
                        st.session_state[state_key] = True

                b1, b2, b3 = st.columns([1, 1, 2])

                with b1:
                    st.button(
                        "Select all",
                        key="select_all_extra",
                        on_click=set_extra_selection,
                        args=(variable_candidates, True)
                    )

                with b2:
                    st.button(
                        "Clear all",
                        key="clear_all_extra",
                        on_click=set_extra_selection,
                        args=(variable_candidates, False)
                    )

                check_cols = st.columns(2)

                for i, col in enumerate(variable_candidates):
                    with check_cols[i % 2]:
                        checked = st.checkbox(
                            str(col),
                            key=f"extra_{col}"
                        )

                    if checked:
                        selected_extra_columns.append(col)

                st.caption(
                    f"{len(selected_extra_columns)} of "
                    f"{len(variable_candidates)} variables selected."
                )

            else:
                st.info(
                    "No numeric additional-variable columns detected."
                )

            if extra_month_candidates:

                ec1, ec2 = st.columns(2)

                with ec1:
                    extra_month_col = st.selectbox(
                        "Additional file Month/date column",
                        extra_month_candidates,
                        key="additional_month_column"
                    )

                with ec2:
                    if extra_year_candidates:
                        extra_year_col = st.selectbox(
                            "Additional file Year column",
                            extra_year_candidates,
                            key="additional_year_column"
                        )
                    else:
                        extra_year_col = None
                        st.caption(
                            "No separate additional Year column detected."
                        )

            else:
                st.warning(
                    "No Month/date column found. "
                    "The files will be matched by row order."
                )

        if st.button(
            "Validate and Prepare Dataset",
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
                    selected_extra_columns
                )

                st.session_state.prepared_df = prepared
                st.session_state.evaluation_result = None
                st.session_state.forecast_result = None

                st.success("Dataset successfully prepared.")

            except Exception as exc:
                st.session_state.prepared_df = None
                st.error(f"Dataset validation failed: {exc}")

    prepared = st.session_state.prepared_df

    if prepared is not None:

        st.markdown("---")
        st.markdown("### Prepared monthly dataset")

        st.dataframe(
            prepared,
            use_container_width=True
        )

        st.success(
            f"{len(prepared)} monthly records | "
            f"{prepared['Month'].min():%b %Y} to "
            f"{prepared['Month'].max():%b %Y}"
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
                "Missing months: "
                + ", ".join(
                    x.strftime("%b %Y") for x in missing
                )
            )
        else:
            st.success("No missing months detected.")

        st.info(
            "Next: open Forecast & Evaluation to select predictors "
            "and train the LSTM model."
        )


# =========================================================
# FORECAST PAGE
# =========================================================

elif page == "Forecast & Evaluation":

    header(
        "Forecast & Evaluation",
        "Train the LSTM model and evaluate monthly electricity consumption."
    )

    data = st.session_state.prepared_df

    if data is None:
        st.warning(
            "Prepare your dataset first on the Home page."
        )
        st.stop()

    possible_features = [
        c for c in data.columns
        if c not in [
            "Month",
            "Consumption_kWh",
            "_Source_File",
            "_Source_Sheet"
        ]
        and numeric_clean(data[c]).notna().any()
    ]

    st.markdown("### 1. Select operational predictors")

    st.caption(
        "Select the numeric operational variables you want "
        "the LSTM model to use. You may also use historical kWh only."
    )

    selected_features = []

    if possible_features:

        b1, b2, b3 = st.columns([1, 1, 2])

        with b1:
            if st.button(
                "Select all",
                key="select_all_predictors"
            ):
                for feature in possible_features:
                    st.session_state[
                        f"predictor_{feature}"
                    ] = True

        with b2:
            if st.button(
                "Clear all",
                key="clear_all_predictors"
            ):
                for feature in possible_features:
                    st.session_state[
                        f"predictor_{feature}"
                    ] = False

        feature_cols = st.columns(3)

        for i, feature in enumerate(possible_features):

            key = f"predictor_{feature}"

            if key not in st.session_state:
                st.session_state[key] = False

            with feature_cols[i % 3]:
                checked = st.checkbox(
                    str(feature),
                    key=key
                )

            if checked:
                selected_features.append(feature)

        st.caption(
            f"{len(selected_features)} of "
            f"{len(possible_features)} predictors selected."
        )

    else:
        st.info(
            "No numeric operational predictors detected. "
            "The model will use historical kWh only."
        )

    st.markdown("---")
    st.markdown("### 2. LSTM settings")

    a, b, c = st.columns(3)

    with a:
        lookback = st.number_input(
            "Lookback (months)",
            min_value=2,
            max_value=24,
            value=12,
            step=1
        )

    with b:
        max_test = max(1, len(data) - int(lookback) - 6)

        default_test = min(6, max_test)

        test_size = st.number_input(
            "Test months",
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
            0.0,
            0.5,
            0.1,
            0.05
        )

    st.markdown("---")
    st.markdown("### 3. Forecast assumptions")

    st.info(
        "Historical evaluation uses one-step-ahead predictions. "
        "For future forecasting, selected operational predictors "
        "are held at their latest observed values. This is a baseline "
        "scenario and does not predict future operational changes."
    )

    if st.button(
        "Train LSTM and Generate Forecast",
        type="primary",
        use_container_width=True
    ):

        try:
            if len(data) <= int(lookback) + int(test_size) + 5:
                raise ValueError(
                    "Not enough monthly records for the selected settings."
                )

            with st.spinner("Training LSTM model..."):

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
                "LSTM training and forecasting completed."
            )

        except Exception as exc:
            st.error(
                f"Unable to complete forecasting: {exc}"
            )

    result = st.session_state.evaluation_result
    forecast = st.session_state.forecast_result

    if result is not None and forecast is not None:

        st.markdown("---")
        st.markdown("### Model performance")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "MAE",
            f"{result['metrics']['MAE']:,.2f} kWh"
        )

        m2.metric(
            "RMSE",
            f"{result['metrics']['RMSE']:,.2f} kWh"
        )

        mape_value = result["metrics"]["MAPE"]

        m3.metric(
            "MAPE",
            "N/A" if np.isnan(mape_value)
            else f"{mape_value:.2f}%"
        )

        with st.expander("Understand the evaluation metrics"):

            st.markdown("""
            **MAE — Mean Absolute Error**

            Measures the average absolute difference between actual
            and predicted kWh. Lower values indicate better predictions.

            **RMSE — Root Mean Squared Error**

            Measures prediction errors while giving greater weight
            to larger errors. It is expressed in kWh. Lower is better.

            **MAPE — Mean Absolute Percentage Error**

            Measures the average absolute prediction error in percentage.
            It is undefined when actual values are zero.

            These metrics describe the selected historical test period
            and do not guarantee future forecasting accuracy.
            """)

        evaluation = result["evaluation"].copy()

        st.markdown("### Historical test results")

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
            name="Actual kWh"
        ))

        fig.add_trace(go.Scatter(
            x=evaluation["Month"],
            y=evaluation["Predicted_kWh"],
            mode="lines+markers",
            name="Predicted kWh"
        ))

        fig.update_layout(
            title="Actual vs. Predicted — Historical Test Period",
            xaxis_title="Month",
            yaxis_title="Consumption (kWh)",
            template="plotly_white",
            height=420,
            legend=dict(
                orientation="h",
                y=1.12
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### Future monthly forecast")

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
            name="Historical kWh"
        ))

        future_fig.add_trace(go.Scatter(
            x=forecast["Month"],
            y=forecast["Forecast_kWh"],
            mode="lines+markers",
            name="Forecast kWh",
            line=dict(dash="dash")
        ))

        future_fig.update_layout(
            title="Historical Consumption and Future Forecast",
            xaxis_title="Month",
            yaxis_title="Consumption (kWh)",
            template="plotly_white",
            height=430,
            legend=dict(
                orientation="h",
                y=1.12
            )
        )

        st.plotly_chart(
            future_fig,
            use_container_width=True
        )

        st.download_button(
            "Download forecast CSV",
            forecast.to_csv(index=False).encode("utf-8"),
            "lstm_monthly_forecast.csv",
            "text/csv"
        )

        st.download_button(
            "Download test results CSV",
            evaluation.to_csv(index=False).encode("utf-8"),
            "lstm_test_results.csv",
            "text/csv"
        )


# =========================================================
# HOW TO USE
# =========================================================

elif page == "How to Use":

    header(
        "User Guide",
        "Prepare your monthly records and generate an LSTM forecast."
    )

    st.markdown("""
    ### Recommended dataset structure

    Use one row per month.

    Recommended columns may include:

    - Month and Year, or a date column such as `2024-01`
    - Electricity consumption in kWh
    - Total manpower
    - Production volume
    - LPG consumption
    - Operating time
    - Non-operating time
    - Diesel consumption
    - Peak demand in kW, if available

    ### Supported files

    - CSV
    - XLSX
    - XLS

    Multiple files and worksheets are supported.

    ### Data preparation reminders

    1. Use one record per month.
    2. Check that kWh values are numeric and nonnegative.
    3. Check for duplicate months.
    4. Check for missing months.
    5. Keep units consistent.
    6. Select only predictors with reliable historical data.

    ### Forecasting assumptions

    Historical evaluation uses one-step-ahead predictions.

    Future operational predictors are held at their latest
    observed values. Therefore, future changes in manpower,
    production, operating hours, or fuel consumption are not
    automatically represented in the forecast.
    """)


# =========================================================
# ABOUT
# =========================================================

elif page == "About":

    header(
        "About Load Forecast Studio",
        "LSTM edition for monthly electricity consumption forecasting."
    )

    st.markdown("""
    ### Purpose

    This application prepares monthly electricity and operational
    data, trains a Long Short-Term Memory (LSTM) model, evaluates
    historical predictions, and generates future monthly kWh estimates.

    ### Forecasting target

    The target variable is monthly electricity consumption in kWh.

    Peak demand in kW, electricity cost, manpower, production,
    operating hours, and fuel consumption are separate variables.
    They are not interchangeable with the kWh target.

    ### Responsible use

    Forecasts are estimates. Their accuracy depends on data quality,
    the selected evaluation period, model settings, and assumptions.

    Do not upload confidential information unless you are authorized
    to use it.
    """)

    st.caption(
        "Load Forecast Studio — LSTM Edition"
    )
