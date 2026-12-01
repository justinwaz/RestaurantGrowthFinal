# Fetches fresh public data, matches verified fiscal dates, and recalculates the model inputs.
#Lets users refresh inputs without retraining the model.

import pandas as pd
import yfinance as yf


def refresh_company(ticker, company, category, verified_history):
    """Retrieve public annual data using verified fiscal closing dates."""

    stock = yf.Ticker(ticker)

    # Fetch annual statements again instead of relying on our saved revenues
    statement = stock.get_income_stmt(freq="yearly", pretty=True)

    if statement.empty or "Total Revenue" not in statement.index:
        raise ValueError("Annual revenue data is currently unavailable.")

    history = (
        statement.loc["Total Revenue"]
        .dropna()
        .rename("revenue")
        .rename_axis("provider_period_end")
        .reset_index()
    )

    history["provider_period_end"] = pd.to_datetime(
        history["provider_period_end"]
    )
    history["revenue"] = pd.to_numeric(
        history["revenue"], errors="raise"
    )

    history = history.sort_values("provider_period_end").reset_index(drop=True)

    if len(history) < 2:
        raise ValueError("At least two annual revenue records are required.")

    if history["provider_period_end"].duplicated().any():
        raise ValueError("Duplicate annual periods were returned.")

    # Look up actual fiscal dates previously checked against company filings
    date_lookup = verified_history.loc[
        verified_history["ticker"] == ticker,
        ["provider_period_end", "fiscal_year", "fiscal_period_end"]
    ].copy()

    date_lookup["provider_period_end"] = pd.to_datetime(
        date_lookup["provider_period_end"]
    )
    date_lookup["fiscal_period_end"] = pd.to_datetime(
        date_lookup["fiscal_period_end"]
    )

    history = history.merge(
        date_lookup,
        on="provider_period_end",
        how="left",
        validate="one_to_one"
    )

    # Require verified dates for every returned period
    unknown = history["fiscal_period_end"].isna()

    if unknown.any():
        periods = history.loc[
            unknown, "provider_period_end"
        ].dt.strftime("%Y-%m-%d").tolist()

        raise ValueError(
            "New annual periods require fiscal-date verification: "
            + ", ".join(periods)
            + ". Update the verified history before using these periods."
        )

    history = history.sort_values("fiscal_period_end").reset_index(drop=True)

    # Request prices covering all verified annual closing dates
    start = history["fiscal_period_end"].min() - pd.Timedelta(days=7)
    end = history["fiscal_period_end"].max() + pd.Timedelta(days=1)

    price_history = stock.history(
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=False
    )

    if price_history.empty:
        raise ValueError("Stock-price data is currently unavailable.")

    # Close excludes dividend adjustment, matching our price-change input
    prices = price_history["Close"].dropna()
    prices.index = prices.index.tz_localize(None).normalize()
    prices = prices.sort_index()

    closing_prices = []
    closing_dates = []

    for fiscal_end in history["fiscal_period_end"]:
        available = prices.loc[
            (prices.index <= fiscal_end)
            & (prices.index >= fiscal_end - pd.Timedelta(days=7))
        ]

        if available.empty:
            raise ValueError(
                f"No closing price near {fiscal_end:%Y-%m-%d}."
            )

        closing_prices.append(float(available.iloc[-1]))
        closing_dates.append(available.index[-1])

    history["stock_price"] = closing_prices
    history["price_date"] = closing_dates

    # Calculate both predictors over matching annual periods
    history["previous_revenue"] = history["revenue"].shift(1)
    previous_price = history["stock_price"].shift(1)

    consecutive = (
        history["fiscal_year"].diff().eq(1)
        & history["fiscal_period_end"].diff().dt.days.between(330, 400)
    )

    history["revenue_growth"] = (
        history["revenue"] / history["previous_revenue"] - 1
    ).where(
        consecutive
        & (history["previous_revenue"] > 0)
        & (history["revenue"] >= 0)
    )

    history["stock_price_change"] = (
        history["stock_price"] / previous_price - 1
    ).where(
        consecutive
        & (previous_price > 0)
        & (history["stock_price"] > 0)
    )

    # Add labels and the time this refresh occurred
    history["ticker"] = ticker
    history["company"] = company
    history["category"] = category
    history["retrieved_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()

    # Use the latest annual record without falling back to an older one
    latest = history.iloc[-1].copy()

    if latest[["revenue_growth", "stock_price_change"]].isna().any():
        raise ValueError("The latest annual record lacks valid model inputs.")

    latest["target_year"] = int(latest["fiscal_year"]) + 1
    latest["benchmark_growth"] = latest["revenue_growth"]
    latest["benchmark_revenue"] = (
        latest["revenue"] * (1 + latest["revenue_growth"])
    )

    return history, latest
