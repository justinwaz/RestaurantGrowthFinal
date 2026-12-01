"""Restaurant revenue forecasts, historical checks, and project documentation."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from forecast import predict_growth
from public_data import refresh_company

BASE = Path(__file__).resolve().parent
REPOSITORY = ""  # Optional: paste the URL of your new GitHub repository here.
st.set_page_config(page_title="Restaurant Revenue Forecast", page_icon="🍽️", layout="wide")

# Small saved files are read directly: no training occurs in this app.
model = json.loads((BASE / "model_parameters.json").read_text())
evaluation = json.loads((BASE / "evaluation.json").read_text())
history = pd.read_csv(BASE / "public_company_history.csv", parse_dates=["fiscal_period_end"])
history = history.sort_values(["ticker", "fiscal_year"])
companies = history[["ticker", "company", "category"]].drop_duplicates("ticker")
names = companies.set_index("ticker")["company"].to_dict()

# Business descriptions are context, not extra model predictors.
BACKGROUNDS = {
    "MCD": ("McDonald's combines franchised restaurants with company-operated locations.",
            "https://corporate.mcdonalds.com/"),
    "WING": ("Wingstop specializes in chicken wings and related offerings, primarily through franchisees.",
             "https://ir.wingstop.com/"),
    "CMG": ("Chipotle is a fast-casual restaurant company serving burritos, bowls, tacos, and salads.",
            "https://ir.chipotle.com/"),
    "SHAK": ("Shake Shack operates burger restaurants and also licenses locations.",
             "https://investor.shakeshack.com/overview/"),
    "SBUX": ("Starbucks sells coffee, beverages, and food through operated and licensed locations.",
             "https://investor.starbucks.com/"),
    "TXRH": ("Texas Roadhouse's restaurant group includes Texas Roadhouse, Bubba's 33, and Jaggers.",
             "https://www.texasroadhouse.com/our-brands"),
    "EAT": ("Brinker International's restaurant brands include Chili's and Maggiano's Little Italy.",
            "https://investors.brinker.com/overview/default.aspx"),
    "CAKE": ("The Cheesecake Factory group includes its namesake restaurants, North Italia, and other concepts.",
             "https://investors.thecheesecakefactory.com/")
}


def company_records(symbol):
    """Use a successful session refresh, otherwise the saved annual history."""
    if symbol in st.session_state["refreshed_data"]:
        return st.session_state["refreshed_data"][symbol], "Refreshed this session"
    return history.loc[history["ticker"] == symbol].copy(), "Saved public-data snapshot"


def latest_record(symbol):
    records, status = company_records(symbol)
    # The latest row supplies inputs; forecasts are calculated when needed.
    return records.sort_values("fiscal_year").iloc[-1], status


def show_prediction(result, revenue):
    """Reuse one display for the company forecast and hypothetical scenarios."""
    growth = result["predicted_growth"]
    lower, upper = result["lower_growth"], result["upper_growth"]
    left, right = st.columns(2)
    left.metric("Predicted revenue growth", f"{growth:.2%}")
    right.metric("Predicted annual revenue", f"${revenue * (1 + growth) / 1e9:.2f} billion")
    st.info(f"Model-based 95% prediction interval: **{lower:.2%} to {upper:.2%}**")
    st.write(f"Corresponding revenue range: **${revenue * (1 + lower) / 1e9:.2f} billion "
             f"to ${revenue * (1 + upper) / 1e9:.2f} billion**.")
    st.caption("The interval describes uncertainty about an individual outcome. It is approximate: "
               "the model was fitted to winsorized outcomes, and future coverage is not guaranteed.")
    if lower <= 0 <= upper:
        st.caption("Both declining and increasing revenue fall within this range.")
    if lower < -1:
        st.warning("The lower bound implies negative revenue, a limitation of the linear model.")
    if result["inputs_capped"]:
        st.info("An extreme input was capped at the saved training limits.")
        st.write({name: f"{value:.2%}" for name, value in result["inputs_used"].items()})


def show_history(records):
    """Plot annual observations and show their underlying values."""
    chart = records.copy()
    chart["Fiscal year"] = chart["fiscal_year"].astype(int).astype(str)
    chart["Revenue ($ billions)"] = chart["revenue"] / 1e9
    fig = px.line(chart, x="Fiscal year", y="Revenue ($ billions)", markers=True)
    fig.update_traces(line_color="#38BDF8", line_width=3)
    fig.update_xaxes(type="category")
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, width="stretch", key="revenue_history")
    st.caption("Each point is one annual observation; the lines do not represent monthly data.")
    table = records[["fiscal_year", "revenue", "revenue_growth", "stock_price_change"]].rename(columns={
        "fiscal_year": "Fiscal year", "revenue": "Revenue", "revenue_growth": "Revenue growth",
        "stock_price_change": "Stock-price change"
    })
    st.dataframe(table.style.format({"Fiscal year": "{:.0f}", "Revenue": "${:,.0f}",
                 "Revenue growth": "{:.2%}", "Stock-price change": "{:.2%}"}, na_rep="—"), hide_index=True)


def show_comparison():
    selected = st.multiselect("Choose two or more companies", list(names),
                             default=[s for s in ["MCD", "CMG", "TXRH"] if s in names],
                             format_func=lambda s: names[s], key="compare_companies")
    if len(selected) < 2:
        st.info("Select at least two companies.")
        return
    rows = []
    for symbol in selected:
        current, status = latest_record(symbol)
        result = predict_growth(current["revenue_growth"], current["stock_price_change"], model)
        rows.append({
            "Company": names[symbol], "Target fiscal year": int(current["fiscal_year"]) + 1,
            "Latest actual growth": current["revenue_growth"], "Predicted growth": result["predicted_growth"],
            "Predicted revenue ($ billions)": current["revenue"] * (1 + result["predicted_growth"]) / 1e9,
            "Lower growth bound": result["lower_growth"], "Upper growth bound": result["upper_growth"],
            "Input fiscal year ended": pd.Timestamp(current["fiscal_period_end"]).strftime("%b %d, %Y"),
            "Inputs capped": result["inputs_capped"], "Data status": status
        })
    table = pd.DataFrame(rows)
    if table["Target fiscal year"].nunique() > 1:
        st.warning("These companies have different target fiscal years; charts are grouped by year.")
    for year, group in table.groupby("Target fiscal year"):
        # Side-by-side bars compare rates; stacking would incorrectly add them.
        chart = group.melt(id_vars="Company", value_vars=["Latest actual growth", "Predicted growth"],
                           var_name="Measure", value_name="Growth (%)")
        chart["Growth (%)"] *= 100
        fig = px.bar(chart, x="Growth (%)", y="Company", color="Measure", barmode="group",
                     orientation="h", text_auto=".2f", title=f"Growth comparison — fiscal {year}",
                     color_discrete_map={"Latest actual growth": "#94A3B8", "Predicted growth": "#38BDF8"})
        fig.update_layout(height=max(280, len(group) * 95 + 100), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch", key=f"comparison_{year}")
    st.caption("Bars show point estimates. The table below includes the model-based 95% prediction intervals.")
    formats = {column: "{:.2%}" for column in ["Latest actual growth", "Predicted growth",
                                               "Lower growth bound", "Upper growth bound"]}
    formats["Predicted revenue ($ billions)"] = "${:.2f}"
    st.dataframe(table.style.format(formats), hide_index=True)
    st.caption("Compare fiscal periods and business structures as well as growth rates. "
               "Revenue covers the consolidated reporting company, which may include multiple brands.")


def show_historical_check(records, symbol):
    """Use the earlier model so later known outcomes were not used to fit it."""
    historical_model = evaluation["historical_model"]
    examples = records.sort_values("fiscal_year").copy()
    examples["target_year"] = examples["fiscal_year"].shift(-1)
    examples["actual_revenue"] = examples["revenue"].shift(-1)
    examples["actual_growth"] = examples["actual_revenue"] / examples["revenue"] - 1
    valid = ((examples["target_year"] == examples["fiscal_year"] + 1)
             & (examples["target_year"] > historical_model["last_training_target_year"])
             & (examples["revenue"] > 0) & (examples["actual_revenue"] >= 0))
    examples = examples.loc[valid].dropna(subset=["revenue_growth", "stock_price_change", "actual_growth"])
    if examples.empty:
        st.info("There are not enough consecutive annual records for a historical example.")
        return
    year = st.selectbox("Target fiscal year", examples["target_year"].astype(int).tolist(),
                        key=f"historical_year_{symbol}")
    row = examples.loc[examples["target_year"] == year].iloc[0]
    result = predict_growth(row["revenue_growth"], row["stock_price_change"], historical_model)
    predicted, actual = result["predicted_growth"], row["actual_growth"]
    st.write(f"**{names[symbol]}:** fiscal {int(row['fiscal_year'])} inputs → fiscal {year} outcome.")
    prediction_col, actual_col, error_col = st.columns(3)
    prediction_col.metric("Predicted growth", f"{predicted:.2%}")
    actual_col.metric("Actual growth", f"{actual:.2%}")
    error_col.metric("Absolute prediction error", f"{abs(predicted - actual) * 100:.2f} percentage points")
    st.write(f"Predicted revenue: **${row['revenue'] * (1 + predicted) / 1e9:.2f} billion**. "
             f"Actual revenue: **${row['actual_revenue'] / 1e9:.2f} billion**.")
    lower, upper = result["lower_growth"], result["upper_growth"]
    inside = lower <= actual <= upper
    st.write(f"95% prediction interval: **{lower:.2%} to {upper:.2%}**. Actual growth was "
             f"**{'inside' if inside else 'outside'}** this range.")
    benchmark = row["revenue_growth"]
    st.write(f"Repeat-growth benchmark: **{benchmark:.2%}**; absolute error: "
             f"**{abs(benchmark - actual) * 100:.2f} percentage points**.")
    st.caption(f"Inputs: {row['revenue_growth']:.2%} revenue growth, "
               f"{row['stock_price_change']:.2%} stock-price change. Inputs capped: {result['inputs_capped']}.")
    st.caption("Retrospective example using current snapshots and an earlier model trained on 2004–2021 outcomes. "
               "Some examples overlap model selection. Being inside a wide interval does not imply a close forecast.")


# Select a company and optionally refresh its annual public inputs.
st.title("Restaurant Revenue Forecast")
st.write("Explore next-year company revenue growth and the uncertainty around it.")
symbols = list(names)
ticker = st.sidebar.selectbox("Select a company", symbols, index=symbols.index("MCD"),
                             format_func=lambda s: f"{names[s]} ({s})", key="selected_company")
st.session_state.setdefault("refreshed_data", {})
company = companies.loc[companies["ticker"] == ticker].iloc[0]
if st.sidebar.button("Refresh public data", key=f"refresh_{ticker}"):
    try:
        with st.spinner("Retrieving annual public inputs..."):
            refreshed, _ = refresh_company(ticker, names[ticker], company["category"], history)
        st.session_state["refreshed_data"][ticker] = refreshed
        st.sidebar.success("Public data refreshed.")
    except Exception as error:
        st.sidebar.error(f"Refresh failed: {error}")
        st.sidebar.info("The previously available data remains displayed.")
records, status = company_records(ticker)
current, _ = latest_record(ticker)
st.sidebar.caption(status)
st.sidebar.caption("Forecasts cover consolidated company revenue, potentially including multiple brands.")

forecast_tab, performance_tab, source_tab, attribution_tab, help_tab = st.tabs([
    "📈 Revenue forecast", "📊 Model performance", "💻 App source code",
    "📎 Sources & attribution", "📚 Theory & help"
])

with forecast_tab:
    input_year, target_year = int(current["fiscal_year"]), int(current["fiscal_year"]) + 1
    st.subheader(f"{names[ticker]}: fiscal {target_year} forecast")
    description, company_url = BACKGROUNDS[ticker]
    st.write(description)
    st.caption(f"{ticker} · {company['category']}")
    revenue_col, growth_col = st.columns(2)
    revenue_col.metric("Latest annual revenue", f"${current['revenue'] / 1e9:.2f} billion")
    growth_col.metric("Latest annual revenue growth", f"{current['revenue_growth']:.2%}")
    closing_date = pd.Timestamp(current["fiscal_period_end"]).strftime("%b %d, %Y")
    retrieved = pd.to_datetime(current["retrieved_at_utc"], utc=True).strftime("%b %d, %Y, %H:%M UTC")
    st.caption(f"Fiscal {input_year}, ended {closing_date}. {status}. Retrieved: {retrieved}.")
    result = predict_growth(current["revenue_growth"], current["stock_price_change"], model)
    st.divider()
    show_prediction(result, current["revenue"])
    st.write(f"The estimate describes revenue growth from fiscal {input_year} to fiscal {target_year}.")
    st.caption(f"Annual inputs: {current['revenue_growth']:.2%} revenue growth and "
               f"{current['stock_price_change']:.2%} stock-price change.")
    benchmark = current["revenue_growth"]
    st.write(f"**Repeat-current-growth benchmark:** {benchmark:.2%} growth, equivalent to "
             f"**${current['revenue'] * (1 + benchmark) / 1e9:.2f} billion** in revenue.")
    st.caption("The target year may already be underway. Inputs use annual reporting periods and fiscal-year-end prices.")
    with st.expander("View revenue history"):
        st.markdown(f"[Company reporting source]({company_url})")
        show_history(records)
    with st.expander("Compare companies"):
        show_comparison()
    with st.expander("Try different assumptions"):
        st.caption("Changes are hypothetical sensitivity checks, not causal effects.")
        revenue = st.number_input("Starting annual revenue ($)", min_value=1.0,
                                  value=float(current["revenue"]), step=1e6, key=f"revenue_{ticker}")
        growth = st.number_input("Current revenue growth (%)", min_value=-100.0,
                                 value=float(current["revenue_growth"] * 100), step=1.0, key=f"growth_{ticker}")
        stock = st.number_input("Annual stock-price change (%)", min_value=-100.0,
                                value=float(current["stock_price_change"] * 100), step=1.0, key=f"stock_{ticker}")
        show_prediction(predict_growth(growth / 100, stock / 100, model), revenue)

with performance_tab:
    st.subheader("How well did the approach perform?")
    performance = pd.DataFrame(evaluation["model_comparison"])
    yearly = pd.DataFrame(evaluation["by_year"])
    summary = evaluation["summary"]
    mae_column = "MAE (percentage points)"
    selected = performance.loc[(performance["Data"] == "Winsorized")
                               & (performance["Model"] == "Growth + stock-price change")].iloc[0]
    benchmark = performance.loc[(performance["Data"] == "Original")
                                & (performance["Model"] == "Repeat current growth")].iloc[0]
    st.write(f"Across **{int(selected['Observations'])} company-year examples**, the selected approach "
             f"missed actual growth by an average of **{selected[mae_column]:.2f} percentage points**.")
    left, right = st.columns(2)
    left.metric("Model MAE", f"{selected[mae_column]:.2f} percentage points")
    right.metric("Original benchmark MAE", f"{benchmark[mae_column]:.2f} percentage points")
    st.caption("MAE is average absolute error: predicting 6% when actual growth is 10% gives a 4-point error.")
    st.write("Training outcomes: **2004–2021**. Evaluation outcomes: **2022–2025**. "
             "These results informed selection; they are not an independent test of the final refit.")
    left, right = st.columns(2)
    left.metric("Actual outcomes inside intervals", f"{summary['interval_coverage']:.1%}")
    right.metric("Average interval width", f"{summary['average_interval_width_pp']:.2f} percentage points")
    st.caption("These are the earlier model's intervals. High coverage with wide ranges still means limited individual precision.")
    with st.expander("Compare all models and benchmarks"):
        st.dataframe(performance.sort_values(mae_column).style.format({mae_column: "{:.2f}"}), hide_index=True)
        st.write("Winsorized regressions cap training inputs and outcomes at training 1st/99th percentiles. "
                 "Evaluation inputs use those same limits. The winsorized benchmark repeats capped current growth.")
        st.caption("Actual evaluation outcomes remain uncapped for every approach. "
                   "The small advantage over the growth-only regression is not proof of statistical significance.")
    with st.expander("View performance by target year"):
        yearly = yearly.rename(columns={"target_year": "Target fiscal year", "observations": "Observations",
                                        "model_mae_pp": "Model MAE", "benchmark_mae_pp": "Original benchmark MAE",
                                        "interval_coverage": "Interval coverage"})
        st.dataframe(yearly.style.format({"Model MAE": "{:.2f}", "Original benchmark MAE": "{:.2f}",
                                          "Interval coverage": "{:.1%}"}), hide_index=True)
        st.caption("MAE is in percentage points. The yearly benchmark repeats uncapped current growth.")
    with st.expander("Compare a past prediction with the actual outcome"):
        show_historical_check(records, ticker)

with source_tab:
    st.subheader("Application and training source code")
    if REPOSITORY:
        st.markdown(f"[Open the GitHub repository]({REPOSITORY})")
    files = {"streamlit_app.py": "Interface and results display.",
             "forecast.py": "Saved regression and prediction-interval calculations.",
             "public_data.py": "Public annual inputs and fiscal-date checks.",
             "training_analysis.py": "Model preparation, estimation, evaluation, and export."}
    filename = st.selectbox("Choose a code file", list(files), key="source_file")
    st.caption(files[filename])
    if (BASE / filename).is_file():
        code = (BASE / filename).read_text()
        st.download_button("Download this code file", code, file_name=filename, mime="text/plain")
        st.code(code, language="python", line_numbers=True)
    else:
        st.info(f"Upload {filename} to the repository root to display it here.")
    st.caption("Training runs separately with the required historical data. The app reads its saved outputs.")

with attribution_tab:
    st.subheader("Sources & attribution")
    st.markdown("""
**Authors:** Justin Wang and Chris Xuan.

**Data sources**
- [WRDS / Compustat](https://wrds-www.wharton.upenn.edu/): historical training and evaluation data.
- [Yahoo Finance](https://finance.yahoo.com/) through [yfinance](https://ranaroussi.github.io/yfinance/): public annual inputs.
- Company filings and investor-relations releases: fiscal dates and company descriptions.

**Libraries and documentation**
- [Streamlit](https://docs.streamlit.io/): interface and interactive controls.
- [pandas](https://pandas.pydata.org/docs/) and [NumPy](https://numpy.org/doc/): tables and numerical calculations.
- [statsmodels](https://www.statsmodels.org/stable/): OLS estimation in the training analysis.
- [SciPy](https://docs.scipy.org/doc/scipy/): Student-t critical values for prediction intervals.
- [Plotly](https://plotly.com/python/): revenue and comparison charts.
- [yfinance](https://ranaroussi.github.io/yfinance/): public-data retrieval.

**Methods:** Course concepts in regression, financial ratios, winsorization, and model evaluation;
[NIST's explanation of prediction intervals](https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd512.htm).

**AI assistance:** ChatGPT assisted with code generation, debugging, data-preparation logic,
model-comparison experiments, interface organization, and explanations.
Forecasts are calculated by the saved regression model.
""")
    st.markdown(f"[Reporting source for {names[ticker]}]({BACKGROUNDS[ticker][1]})")

with help_tab:
    st.subheader("Theory & help")
    st.write("Choose a company, check its input year, and read the forecast alongside its interval and benchmark. "
             "Expand the optional tools or use Model performance to check historical evidence.")
    with st.expander("What does the model predict?", expanded=True):
        st.markdown("""
The outcome is **next-year revenue growth**: following-year revenue divided by current revenue, minus one.
The predictors are **current revenue growth** and **annual split-adjusted stock-price change**, excluding dividends.
The dollar forecast is current revenue multiplied by one plus predicted growth. Revenue is different from profit.

The same pooled regression is used for every company. Categories are descriptive; coefficients describe associations.
The reporting company may include several brands, and franchise structures affect reported revenue.
""")
        st.latex(r"\widehat{g}_{t+1}=\beta_0+\beta_1g_t+\beta_2s_t")
        st.dataframe(pd.DataFrame({"Term": model["feature_order"], "Coefficient": model["coefficients"]})
                     .style.format({"Coefficient": "{:.6f}"}), hide_index=True)
        st.caption("Growth inputs use decimals: 0.10 means 10%. OLS minimizes squared training errors.")
    with st.expander("How were data prepared and models evaluated?"):
        st.markdown("""
- The original SIC 5812 sample contained 1,715 records across 176 companies; the expanded download added seven records.
- Active and inactive firms were included. RBI LP was excluded to avoid overweighting overlapping RBI financial results.
- Growth was calculated within companies across consecutive fiscal years, with valid denominators and complete inputs.
- Training inputs and outcomes were capped at their 1st/99th percentiles. Evaluation inputs used training limits;
  actual evaluation outcomes were left unchanged. Final-refit limits were recalculated on the final training sample.
- The initial six regressions compared growth alone, growth plus CAPEX-ratio change, and growth plus stock-price change,
  using original and winsorized values. The last approach had the lowest MAE among those six candidates.
- MAE is the mean absolute prediction error in percentage points. It is not an accuracy percentage.
""")
        st.write(f"**Final training sample:** {model['training_observations']:,} observations across "
                 f"{model['training_companies']} companies; target years "
                 f"{model['first_target_year']}–{model['last_target_year']}.")
        st.caption("The final model does not require CAPEX data. Historical evaluation uses the earlier fitted model.")
    with st.expander("Why are the 95% intervals wide?"):
        st.markdown("""
Prediction intervals include uncertainty in the fitted relationship **and** variation in individual outcomes.
They aim for 95% coverage under the model assumptions; they do not mean the point prediction is 95% accurate.
Much company-year variation remains unexplained, producing wide and often similarly sized intervals.

A range crossing zero permits both a decline and an increase. It is not a test of whether a regression coefficient is zero.
The model was fitted to capped outcomes, so these are approximate intervals for actual growth.
Historical coverage does not guarantee future coverage.
""")
    with st.expander("Dates, refresh, and limitations"):
        st.markdown("""
- Each forecast targets the fiscal year after the latest usable annual input. Companies may therefore have different targets.
- Refresh retrieves annual public inputs and fiscal-year-end prices; it does not retrain the model or use today's stock price.
- Newly returned annual periods need verified fiscal dates. If refresh fails, the saved or previously refreshed data remains.
- A missing first growth value usually means there is no preceding annual record in the saved public history.
- Historical checks use current data snapshots and fiscal-year groups, not exact historical publication dates.
- Results informed model selection and further exploration; they are not an untouched independent final test.
- Restaurant openings, same-store sales, acquisitions, demand, and differences in franchise structures can affect accuracy.
  These operating drivers are not directly captured by the two final predictors.
- Scenarios are hypothetical; extreme inputs are capped. Public-company results may not generalize to small private restaurants.
""")
