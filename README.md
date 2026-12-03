# Restaurant Revenue Forecast
**Authors:** Justin Wang and Christopher Xuan

- **Live app:** https://restaurantgrowthfinal.streamlit.app
- **Colab notebook:** https://colab.research.google.com/drive/1byXtLJzB5yjePW4gMPvk2C-6uAuF099x?usp=sharing

This project investigates whether current revenue growth, annual
stock-price change, and changes in investment help predict next-year
revenue growth for restaurant companies.

The selected model uses revenue growth and stock-price change.
Its historical evaluation MAE was 10.06 percentage points across
178 company-year observations. The repeat-current-growth benchmark
had an MAE of 16.64 percentage points; its capped version had an
MAE of 14.76 percentage points.

The selected approach was subsequently refitted using 1,148
observations across 129 companies. The earlier evaluation results
are not an independent test of this final refit.

The app displays forecasts, approximate 95% prediction intervals,
historical comparisons, source code, attribution, and explanations.
