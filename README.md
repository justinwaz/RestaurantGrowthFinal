# 🍽️ Restaurant Revenue Forecast

Project by **Justin Wang and Chris Xuan**.

An interactive **Streamlit** application that estimates next-year revenue growth for restaurant companies, compares forecasts with historical outcomes, and explains the uncertainty surrounding each prediction.

The app features 8 Companies, them being McDonald's, Wingstop, Chipotle, Shake Shack, Starbucks, Texas Roadhouse, Brinker International, and The Cheesecake Factory.

## ✨ Features

The app is organized into five tabs:

1. **📈 Revenue forecast:** View a company's annual revenue, predicted growth, predicted revenue, and model-based 95% prediction interval. Includes further tools to explore revenue history, compare companies, or change assumptions.
2. **📊 Model performance:** Compare regression models and simple benchmarks using mean absolute error (MAE), review results by year, and compare historical forecasts with actual outcomes.
3. **💻 App source code:** View and download the application's Python files and the original Colab notebook's code.
4. **📎 Sources & attribution:** Review the data providers, Python libraries, references, and AI assistance used in the project.
5. **📚 Theory & help:** Learn how the regression works, how to interpret MAE and prediction intervals, and how to use the app.

## 📐 Model and variables

The final model is a pooled ordinary least-squares (OLS) regression:

```math
\widehat{g}_{t+1} = \beta_0 + \beta_1 g_t + \beta_2 s_t
```

- **Next-year revenue growth:** The outcome being predicted, calculated as next-year revenue divided by current revenue, minus one.
- **Current revenue growth:** Current annual revenue divided by prior-year revenue, minus one.
- **Annual stock-price change:** Change in the split-adjusted share price between fiscal-year ends, excluding dividends.
- **Predicted revenue:** Current revenue multiplied by one plus predicted growth.

Growth values enter the model as decimals: `0.10` means `10%`. The same fitted model is used for every company; restaurant categories are descriptive.

We also tested growth-only regressions and regressions combining growth with the year-to-year change in the CAPEX-to-total-assets ratio. CAPEX is **not** included in the final model.

Training predictors and outcomes were winsorized at the 1st and 99th percentiles to limit the influence of extreme values. Historical evaluation used training-derived caps for predictors and unchanged actual outcomes.

## 📊 Historical results

Models were trained using target-year outcomes from **2004–2021** and compared on **178 company-year observations from 2022–2025**.

| Approach | MAE (percentage points) |
| --- | ---: |
| Winsorized growth + stock-price regression | 10.06 |
| Repeat current growth, with capping | 14.76 |
| Repeat current growth, without capping | 16.64 |

**Lower MAE is better.** Predicting 6% growth when actual growth is 10% produces an absolute error of 4 percentage points. MAE averages these absolute errors across observations.

The selected model's historical intervals contained **96.1%** of actual outcomes, with an average width of **68.72 percentage points**. These wide ranges indicate limited precision for individual companies.

These results informed model selection; they are **not an independent test of the final refitted model**. The final model was subsequently fitted on **1,148 observations across 129 companies**, covering target years **2004–2026**.

## 📚 Data sources and libraries

- **WRDS / Compustat:** Historical training and evaluation data for companies classified under SIC 5812.
- **Yahoo Finance through yfinance:** Public annual financial inputs and share-price data.
- **Company filings and investor relations releases:** Fiscal dates and company context.

| Library | Purpose |
| --- | --- |
| Streamlit | App interface and interactive controls |
| pandas and NumPy | Data preparation and numerical calculations |
| statsmodels | OLS estimation in the training analysis |
| SciPy | Student-t critical values for prediction intervals |
| Plotly | Revenue and company-comparison charts |
| yfinance | Public-data retrieval |

**AI assistance:** ChatGPT assisted with code generation, debugging, data preparation, model-comparison experiments, interface organization, and explanations. Forecasts are calculated by the saved regression model.

## 📂 Repository files

| File | Purpose |
| --- | --- |
| `streamlit_app.py` | App layout, controls, results, and documentation |
| `forecast.py` | Growth forecasts and prediction intervals |
| `public_data.py` | Refreshing public company inputs |
| `training_analysis.py` | Core model preparation, estimation, and evaluation |
| `Restaurant_Revenue_Forecast-3.ipynb` | Original analysis, explanations, and outputs |
| `model_parameters.json` | Final fitted model parameters and input limits |
| `evaluation.json` | Historical model parameters and evaluation results |
| `public_company_history.csv` | Saved public company data |
| `requirements.txt` | Python dependencies |
| `README.md` | Project overview |

## ▶️ Run locally

From the repository folder:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app uses saved model parameters; it does not retrain the model when opened. Refreshing public data updates annual inputs, not the regression coefficients.

## 🔎 Interpretation and limitations

- A **95% prediction interval** describes uncertainty about an individual future outcome under model assumptions. It does not mean the point forecast is 95% accurate.
- Because training outcomes were capped, intervals are approximate for actual growth. Historical coverage does not guarantee future coverage.
- A range crossing zero includes both declining and increasing revenue; it is not a test of whether a regression coefficient is zero.
- Forecasts target the fiscal year after each company's latest usable annual input. Companies can therefore have different target years, and the target year may already be underway.
- Historical checks use current data snapshots and fiscal-year groups, rather than reconstructing exact historical publication dates.
- Restaurant openings, same-store sales, acquisitions, and customer demand are not directly included. Revenue covers the consolidated reporting company, and franchise structures affect comparisons.
