import numpy as np
from scipy.stats import t


def predict_growth(revenue_growth, stock_price_change, parameters):
    """Predict growth and an OLS model-based prediction interval."""

    # Inputs use decimals: 0.10 means 10%
    original_inputs = {
        "revenue_growth": float(revenue_growth),
        "stock_price_change": float(stock_price_change)
    }

    if not all(np.isfinite(value) for value in original_inputs.values()):
        raise ValueError("Both inputs must be finite numbers.")

    # Apply the limits saved during final model training
    capped_inputs = {}

    for name, value in original_inputs.items():
        capped_inputs[name] = float(np.clip(
            value,
            parameters["predictor_lower_limits"][name],
            parameters["predictor_upper_limits"][name]
        ))

    # Arrange inputs in the same order as the saved coefficients
    model_inputs = {"Intercept": 1.0, **capped_inputs}

    x = np.array([
        model_inputs[name]
        for name in parameters["feature_order"]
    ])

    coefficients = np.array(parameters["coefficients"])
    covariance = np.array(parameters["covariance_matrix"])

    # Calculate the point prediction
    predicted_growth = float(x @ coefficients)

    # Include both coefficient uncertainty and residual variation
    prediction_variance = (
        parameters["residual_variance"]
        + float(x @ covariance @ x)
    )

    prediction_se = np.sqrt(max(prediction_variance, 0.0))

    critical_value = t.ppf(
        0.975,
        df=parameters["degrees_of_freedom"]
    )

    margin = float(critical_value * prediction_se)

    return {
        "predicted_growth": predicted_growth,
        "lower_growth": predicted_growth - margin,
        "upper_growth": predicted_growth + margin,
        "inputs_used": capped_inputs,
        "inputs_capped": any(
            original_inputs[name] != capped_inputs[name]
            for name in original_inputs
        )
    }

#What it does: Calculates predicted growth and a model-based 95% prediction interval using your saved 
#coefficients and winsorization limits.
#Why: Lets the app make forecasts without retraining the model or accessing WRDS.
