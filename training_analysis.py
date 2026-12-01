"""Reproduce model training and evaluation from the expanded Compustat CSV.

Run separately from Streamlit, in Colab or Python with pandas, numpy, and
statsmodels installed. The raw WRDS CSV is required but is not bundled with the app.
This script exports model_parameters.json and evaluation.json; it does not fetch
public company inputs. Those inputs are handled by public_data.py and saved history.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PREDICTORS = ["revenue_growth", "change_capex_to_assets", "stock_price_change"]
TARGET = "next_year_growth"
FINAL_INPUTS = ["revenue_growth", "stock_price_change"]


def prepare_data(csv_path):
    """Build consecutive-year growth measures within each company."""
    data = pd.read_csv(csv_path, dtype={"gvkey": str})
    data["gvkey"] = data["gvkey"].str.zfill(6)
    data["datadate"] = pd.to_datetime(data["datadate"])
    data = data.loc[data["gvkey"] != "022402"].copy()  # Avoid overlapping RBI LP results.
    data = data.sort_values(["gvkey", "fyear", "datadate"])
    if data.duplicated(["gvkey", "fyear"]).any():
        raise ValueError("Resolve duplicate company-year records before fitting models.")
    groups = data.groupby("gvkey")
    previous_year, next_year = groups["fyear"].shift(1), groups["fyear"].shift(-1)
    previous_revenue, next_revenue = groups["sale"].shift(1), groups["sale"].shift(-1)
    consecutive = data["fyear"] - previous_year == 1
    data["next_statement_date"] = groups["datadate"].shift(-1)
    data["target_year"] = data["fyear"] + 1

    data["revenue_growth"] = (data["sale"] / previous_revenue - 1).where(
        consecutive & (previous_revenue > 0) & (data["sale"] >= 0)
    )
    data[TARGET] = (next_revenue / data["sale"] - 1).where(
        (next_year - data["fyear"] == 1) & (data["sale"] > 0) & (next_revenue >= 0)
    )
    data["capex_ratio"] = (data["capx"] / data["at"]).where(data["at"] > 0)
    previous_capex_ratio = data.groupby("gvkey")["capex_ratio"].shift(1)
    data["change_capex_to_assets"] = (data["capex_ratio"] - previous_capex_ratio).where(consecutive)
    data["adjusted_price"] = (data["prcc_f"] / data["ajex"]).where(
        (data["prcc_f"] > 0) & (data["ajex"] > 0)
    )
    previous_price = data.groupby("gvkey")["adjusted_price"].shift(1)
    data["stock_price_change"] = (data["adjusted_price"] / previous_price - 1).where(
        consecutive & (previous_price > 0)
    )
    data[PREDICTORS + [TARGET]] = data[PREDICTORS + [TARGET]].replace([np.inf, -np.inf], np.nan)
    return data


def export_parameters(fit, lower, upper):
    """Save the numbers forecast.py needs, in a fixed feature order."""
    order = ["Intercept"] + FINAL_INPUTS
    return {
        "feature_order": order,
        "coefficients": fit.params.loc[order].tolist(),
        "covariance_matrix": fit.cov_params().loc[order, order].values.tolist(),
        "residual_variance": float(fit.scale),
        "degrees_of_freedom": float(fit.df_resid),
        "predictor_lower_limits": lower[FINAL_INPUTS].to_dict(),
        "predictor_upper_limits": upper[FINAL_INPUTS].to_dict()
    }


def run_analysis(csv_path, output_dir):
    data = prepare_data(csv_path)
    model_columns = PREDICTORS + [TARGET]

    # 1. Freeze the original comparison window, including both period-end dates.
    # A fiscal-year label alone does not identify the calendar closing year.
    cutoff = pd.Timestamp("2025-12-31")
    comparison = data.loc[(data["datadate"] <= cutoff)
                          & (data["next_statement_date"] <= cutoff)].dropna(subset=model_columns)
    train = comparison.loc[comparison["target_year"] <= 2021].copy()
    test = comparison.loc[comparison["target_year"].between(2022, 2025)].copy()
    if train.empty or test.empty:
        raise ValueError("The CSV must supply complete examples in both historical periods.")

    # 2. Estimate limits using training data only. Evaluation outcomes stay uncapped.
    lower, upper = train[model_columns].quantile(.01), train[model_columns].quantile(.99)
    train_capped, test_capped = train.copy(), test.copy()
    train_capped[model_columns] = train[model_columns].clip(lower, upper, axis="columns")
    test_capped[PREDICTORS] = test[PREDICTORS].clip(lower[PREDICTORS], upper[PREDICTORS], axis="columns")

    # 3. Compare three specifications, with and without winsorization.
    formulas = {
        "Growth only": "next_year_growth ~ revenue_growth",
        "Growth + CAPEX change": "next_year_growth ~ revenue_growth + change_capex_to_assets",
        "Growth + stock-price change": "next_year_growth ~ revenue_growth + stock_price_change"
    }
    fits, scores = {}, []
    for treatment, fitting_data, prediction_data in [
        ("Original", train, test), ("Winsorized", train_capped, test_capped)
    ]:
        for name, formula in formulas.items():
            fit = smf.ols(formula, data=fitting_data).fit()
            fits[(treatment, name)] = fit
            predicted = fit.predict(prediction_data)
            scores.append({"Data": treatment, "Model": name, "Observations": len(test),
                           "MAE (percentage points)": float((test[TARGET] - predicted).abs().mean() * 100)})
    for treatment, predicted in [("Original", test["revenue_growth"]),
                                  ("Winsorized", test_capped["revenue_growth"])]:
        scores.append({"Data": treatment, "Model": "Repeat current growth", "Observations": len(test),
                       "MAE (percentage points)": float((test[TARGET] - predicted).abs().mean() * 100)})
    score_table = pd.DataFrame(scores).sort_values("MAE (percentage points)")

    # 4. Evaluate the selected approach and retain the earlier fitted model.
    # This selection is fixed to the approach documented by the project.
    selected = fits[("Winsorized", "Growth + stock-price change")]
    predictions = selected.get_prediction(test_capped).summary_frame(alpha=.05)
    results = test[["target_year"]].copy()
    results["model_mae_pp"] = (test[TARGET] - predictions["mean"]).abs() * 100
    results["benchmark_mae_pp"] = (test[TARGET] - test["revenue_growth"]).abs() * 100
    results["inside"] = ((test[TARGET] >= predictions["obs_ci_lower"])
                         & (test[TARGET] <= predictions["obs_ci_upper"]))
    yearly = results.groupby("target_year").agg(
        observations=("model_mae_pp", "size"), model_mae_pp=("model_mae_pp", "mean"),
        benchmark_mae_pp=("benchmark_mae_pp", "mean"), interval_coverage=("inside", "mean")
    ).reset_index()
    historical = export_parameters(selected, lower, upper)
    historical["last_training_target_year"] = 2021
    evaluation = {
        "historical_model": historical,
        "summary": {
            "evaluation_observations": len(test), "first_target_year": 2022, "last_target_year": 2025,
            "interval_coverage": float(results["inside"].mean()),
            "average_interval_width_pp": float((predictions["obs_ci_upper"] - predictions["obs_ci_lower"]).mean() * 100),
            "note": "Earlier-model results used for selection; not an independent test of the final refit."
        },
        "model_comparison": score_table.to_dict("records"),
        "by_year": yearly.to_dict("records")
    }

    # 5. Refit on all eligible available outcomes; CAPEX is not required here.
    final_columns = FINAL_INPUTS + [TARGET]
    final_data = data.dropna(subset=final_columns).copy()
    final_lower = final_data[final_columns].quantile(.01)
    final_upper = final_data[final_columns].quantile(.99)
    final_capped = final_data.copy()
    final_capped[final_columns] = final_data[final_columns].clip(final_lower, final_upper, axis="columns")
    final_fit = smf.ols(formulas["Growth + stock-price change"], data=final_capped).fit()
    parameters = export_parameters(final_fit, final_lower, final_upper)
    parameters.update({
        "training_outcome_limits": {"lower": float(final_lower[TARGET]), "upper": float(final_upper[TARGET])},
        "training_observations": int(final_fit.nobs),
        "training_companies": int(final_data["gvkey"].nunique()),
        "first_target_year": int(final_data["target_year"].min()),
        "last_target_year": int(final_data["target_year"].max()),
        "growth_units": "decimal: 0.10 means 10%", "winsorization_percentiles": [.01, .99],
        "interval_note": "OLS intervals fitted to winsorized outcomes. Historical coverage belongs to an earlier model."
    })

    # 6. Write app inputs. Public-company history is maintained separately.
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, contents in [("model_parameters.json", parameters), ("evaluation.json", evaluation)]:
        (destination / filename).write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    print(f"Historical training: {len(train)}; evaluation: {len(test)}")
    print(f"Final training: {len(final_data)}; companies: {final_data['gvkey'].nunique()}")
    print(score_table.to_string(index=False))
    print("Final coefficients:", parameters["coefficients"])
    return parameters, evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="tyrdgjgdszzvohpr.csv")
    parser.add_argument("--output-dir", default=".")
    arguments = parser.parse_args()
    run_analysis(arguments.csv, arguments.output_dir)
