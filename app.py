st.success("LSTM training and forecasting completed.")
        except Exception as exc:
            st.error(f"Unable to complete forecasting: {exc}")

    result = st.session_state.evaluation_result
    forecast = st.session_state.forecast_result
    if result is not None and forecast is not None:
        st.markdown("---")
        st.markdown("### Model performance on the historical test period")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{result['metrics']['MAE']:,.2f} kWh")
        m2.metric("RMSE", f"{result['metrics']['RMSE']:,.2f} kWh")
        m3.metric("MAPE", "N/A" if np.isnan(result["metrics"]["MAPE"]) else f"{result['metrics']['MAPE']:.2f}%")

        with st.expander("How should I interpret these metrics?"):
            st.markdown("""
            - **MAE:** average absolute prediction error, expressed in kWh. Lower is better.
            - **RMSE:** gives greater weight to larger errors. Lower is better.
            - **MAPE:** average absolute percentage error. It is not defined for actual values equal to zero.

            These scores describe the selected historical test period. They do not guarantee future accuracy.
            """)

        evaluation = result["evaluation"].copy()
        st.markdown("### Historical test results")
        display_eval = evaluation.copy()
        display_eval["Month"] = pd.to_datetime(display_eval["Month"]).dt.strftime("%B %Y")
        st.dataframe(display_eval, use_container_width=True)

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
    The historical test uses rolling one-step-ahead predictions. For future forecasting, selected predictors
    are held at their latest observed values. Therefore, future operational changes are not represented unless
    future predictor scenarios are added to the application.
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
