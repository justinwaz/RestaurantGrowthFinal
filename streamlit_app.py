"""Restaurant revenue forecasts, historical checks, and project documentation."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from forecast import predict_growth
from public_data import refresh_company

BASE = Path(__file__).resolve().parent
# GitHub and BU-shared Colab links 
REPOSITORY = "https://github.com/justinwaz/RestaurantGrowthFinal/tree/main"
COLAB_URL = "https://colab.research.google.com/drive/1byXtLJzB5yjePW4gMPvk2C-6uAuF099x?usp=sharing"
NOTEBOOK = "Restaurant_Revenue_Forecast.ipynb"  
st.set_page_config(page_title="Restaurant Revenue Forecast", page_icon="🍽️", layout="wide")

# Small saved files are read directly: no training occurs in this app.
model = json.loads((BASE / "model_parameters.json").read_text())
evaluation = json.loads((BASE / "evaluation.json").read_text())
history = pd.read_csv(BASE / "public_company_history.csv", parse_dates=["fiscal_period_end"])
history = history.sort_values(["ticker", "fiscal_year"])
companies = history[["ticker", "company", "category"]].drop_duplicates("ticker")
names = companies.set_index("ticker")["company"].to_dict()

# Business descriptions 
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
    "If the model's assumptions hold, next year's growth should land "
        "inside this range about 95% of the time."

    st.caption("If the model's assumptions hold, next year's growth should land "
        "inside this range about 95% of the time. It is approximate: "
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
    # Format only the display copy so missing growth is not zero.
    formats = {"Fiscal year": "{:.0f}", "Revenue": "${:,.0f}",
               "Revenue growth": "{:.2%}", "Stock-price change": "{:.2%}"}
    for column, pattern in formats.items():
        table[column] = table[column].map(lambda value: "Not available" if pd.isna(value) else pattern.format(value))
    st.dataframe(table, hide_index=True)
    st.caption("The first year has no preceding annual record in this snapshot, so its growth rates are unavailable.")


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
        # Label the two years explicitly: actual growth precedes the forecast year.
        year = int(year)
        actual_label, forecast_label = f"Actual growth — FY{year - 1}", f"Forecast growth — FY{year}"
        chart = group.melt(id_vars="Company", value_vars=["Latest actual growth", "Predicted growth"],
                           var_name="Measure", value_name="Growth (%)")
        chart["Measure"] = chart["Measure"].replace({"Latest actual growth": actual_label, "Predicted growth": forecast_label})
        chart["Growth (%)"] *= 100
        fig = px.bar(chart, x="Growth (%)", y="Company", color="Measure", barmode="group",
                     orientation="h", text_auto=".2f", title=f"FY{year - 1} actual growth and FY{year} forecasts",
                     color_discrete_map={actual_label: "#94A3B8", forecast_label: "#38BDF8"})
        fig.update_layout(height=max(280, len(group) * 95 + 100), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch", key=f"comparison_{year}")
    st.caption("Gray bars show prior-year actual growth; blue bars show next-year forecasts. "
               "This is not a forecast-accuracy test. The table includes model-based 95% prediction intervals.")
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

# Tab 1: Revenue forecast — show forecasts, history, comparisons, and scenarios.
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
        # Millions make large inputs readable; convert back to dollars for revenue outputs.
        revenue_millions = st.number_input("Starting annual revenue ($ millions)", min_value=0.000001,
                                          value=float(current["revenue"] / 1e6), step=1.0, key=f"revenue_millions_{ticker}")
        growth = st.number_input("Current revenue growth (%)", min_value=-100.0,
                                 value=float(current["revenue_growth"] * 100), step=1.0, key=f"growth_{ticker}")
        stock = st.number_input("Annual stock-price change (%)", min_value=-100.0,
                                value=float(current["stock_price_change"] * 100), step=1.0, key=f"stock_{ticker}")
        # Widgets use percentages; the model expects decimals (10% becomes 0.10).
        show_prediction(predict_growth(growth / 100, stock / 100, model), revenue_millions * 1e6)
        
# Tab 2: Model performance — compare models and check predictions against actual outcomes.
with performance_tab:
    st.subheader("How well did the approach perform?")
    st.caption("The repeat-current-growth benchmark assumes next year's growth equals current growth. Lower MAE is better.")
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

# Tab 3: App source code — let users view and download the app and notebook code.
with source_tab:
    st.subheader("Application and training source code")
    for label, url in [("GitHub repository", REPOSITORY), ("Original Colab notebook", COLAB_URL)]:
        if url:
            st.markdown(f"[{label}]({url})")
    st.write("Colab contains the original analysis and public-data preparation. "
             "The training script reproduces the core model training and evaluation.")
    files = {"streamlit_app.py": "Interface and results display.",
             "forecast.py": "Saved regression and prediction-interval calculations.",
             "public_data.py": "Public annual inputs and fiscal-date checks.",
             "training_analysis.py": "Core model preparation, estimation, evaluation, and export.",
             NOTEBOOK: "Original Colab notebook; download to view its text and outputs."}
    filename = st.selectbox("Choose a code file", list(files), key="source_file")
    st.caption(files[filename])
    path = BASE / filename
    if path.is_file():
        contents = path.read_text(encoding="utf-8")
        is_notebook = path.suffix == ".ipynb"
        st.download_button("Download this code file", contents, file_name=filename,
                           mime="application/json" if is_notebook else "text/plain")
        code = contents
        if is_notebook:
            notebook = json.loads(contents)
            code = "\n\n".join(f"# Notebook cell {i}\n" + "".join(cell.get("source", []))
                               for i, cell in enumerate(notebook.get("cells", []), 1) if cell.get("cell_type") == "code")
        st.code(code, language="python", line_numbers=True)
    else:
        st.info(f"Upload {filename} to the repository root to display it here.")
    st.caption("Training runs separately; the app reads saved results. Notebook code is displayed, not executed.")

# Tab 4: Sources & attribution — credit data sources, libraries, references, and AI assistance.
with attribution_tab:
    st.subheader("Sources & attribution")
    st.markdown("""
**Authors:** Justin Wang and Chris Xuan.

**Data sources**
- [WRDS / Compustat](https://wrds-www.wharton.upenn.edu/): Historical financial and stock-price data used to train and evaluate the models.
- [Yahoo Finance](https://finance.yahoo.com/) through [yfinance](https://ranaroussi.github.io/yfinance/):  Public annual revenue and historical stock prices used for company forecasts.
- Company filings and investor-relations releases: fiscal dates and company descriptions.

**Libraries and documentation**
- [Streamlit](https://docs.streamlit.io/): Builds the app's tabs, company selector, input boxes, tables, and forecast displays.; [Plotly](https://plotly.com/python/): charts.
- [pandas](https://pandas.pydata.org/docs/) and [NumPy](https://numpy.org/doc/): tables and calculations.
- [statsmodels](https://www.statsmodels.org/stable/): OLS training; [SciPy](https://docs.scipy.org/doc/scipy/): Student-t interval calculations.
- [yfinance](https://ranaroussi.github.io/yfinance/): public-data retrieval.

**Methods:** Course concepts in regression, financial ratios, winsorization, and evaluation.

**AI assistance:** ChatGPT assisted with code generation, debugging, code cleaning,and explanations. Forecasts are calculated by the saved regression model.
""")
    st.markdown(f"[Reporting source for {names[ticker]}]({BACKGROUNDS[ticker][1]})")

# Tab 5: Theory & help — explain the model, variables, uncertainty, and app controls.
with help_tab:
    st.subheader("Theory & help")
    st.write("Choose a company, check its input year, and read the forecast with its interval and benchmark. "
             "Expand the optional tools or use Model performance to check historical evidence.")
    with st.expander("What does the model predict?", expanded=True):
        st.write("Next-year revenue growth equals following-year revenue divided by current revenue, minus one. "
                 "Predictors are current revenue growth and annual split-adjusted stock-price change, excluding dividends. "
                 "Predicted revenue equals current revenue multiplied by one plus predicted growth. Revenue is not profit.")
        st.latex(r"\widehat{g}_{t+1}=\beta_0+\beta_1g_t+\beta_2s_t")
        # Rename display labels while preserving the saved coefficient order.
        labels = {"Intercept": "Intercept", "revenue_growth": "Revenue growth", "stock_price_change": "Stock-price change"}
        st.dataframe(pd.DataFrame({"Term": [labels.get(term, term) for term in model["feature_order"]],
                                  "Coefficient": model["coefficients"]}).style.format({"Coefficient": "{:.6f}"}), hide_index=True)
        st.caption("Inputs use decimals: 0.10 means 10%. OLS minimizes squared training errors. "
                   "All companies use the same pooled model; categories are descriptive and relationships are not causal.")
    with st.expander("How were data prepared and models evaluated?"):
        st.markdown("""
- The expanded SIC 5812 download contains 1,722 records across 176 companies, seven more records than the original download.
- Active and inactive firms are included. RBI LP is excluded to avoid overweighting overlapping RBI financial results.
- Growth uses consecutive fiscal years within companies, valid denominators, and complete inputs.
- Winsorization caps training inputs and outcomes at their 1st/99th percentiles. Evaluation inputs use those training limits; actual outcomes remain uncapped. Final-refit limits use the final training sample.
- Six initial regressions compare growth alone, growth plus CAPEX/assets-ratio change, and growth plus stock-price change, each with original or winsorized data. The winsorized growth-and-stock model has the lowest MAE among these six.
- CAPEX is capital expenditure; the tested investment variable is the year-to-year change in the CAPEX/assets ratio. It is not used in the final model.
- MAE is mean absolute prediction error in percentage points, not an accuracy percentage.
""")
        st.write(f"**Final training sample:** {model['training_observations']:,} observations across "
                 f"{model['training_companies']} companies; target years {model['first_target_year']}–{model['last_target_year']}.")
    with st.expander("Why are the 95% intervals wide?"):
        st.write("Prediction intervals include uncertainty in the fitted relationship and variation in individual outcomes. "
                 "They aim for 95% coverage under the assumptions, not 95% point-prediction accuracy. "
                 "Substantial unexplained variation produces wide, often similarly sized intervals.")
        st.write("A range crossing zero permits both decline and growth; it does not test whether a coefficient is zero. "
                 "Training outcomes were capped, so intervals are approximate for actual growth. Historical coverage does not guarantee future coverage.")
    with st.expander("Dates, refresh, and limitations"):
        st.markdown("""
- Forecasts target the year after each company's latest usable annual input, so companies can have different target years.
- Refresh retrieves annual inputs and fiscal-year-end prices, not today's price, and does not retrain the model. New periods require verified fiscal dates; a failed refresh retains previous data.
- First-year growth is unavailable without a preceding annual record. Scenarios are hypothetical, and extreme inputs are capped.
- Historical checks use current data snapshots and fiscal-year groups, not exact publication dates. Results informed selection and exploration; they are not an untouched independent test of the final refit.
- Restaurant openings, same-store sales, acquisitions, demand, and franchise structures can affect accuracy but are not directly captured by the two final predictors.
- Revenue covers the consolidated reporting company, potentially including several brands. Public-company results may not generalize to small private restaurants.
""")


