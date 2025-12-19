import pandas as pd
import numpy as np

# Generate synthetic agricultural price data with trend and seasonality
np.random.seed(42)
dates = pd.date_range('2018-01-01', periods=500, freq='D')
n = len(dates)

# Trend
trend = 0.02 * np.arange(n)

# Seasonality (yearly cycle)
seasonal = 3.0 * np.sin(2 * np.pi * (np.arange(n) / 365.25))

# Noise
noise = np.random.normal(0, 0.5, n)

# Price (base 20)
price = 20 + trend + seasonal + noise

df = pd.DataFrame({'date': dates, 'price': price})
df.to_csv('data/example_price_data.csv', index=False)
print(f"Generated {len(df)} rows of synthetic price data")
print(df.head())
