"""Verification inspector utility."""
import pandas as pd

df = pd.read_csv("output/verification.csv")
print("=== First 10 Verification Nodes ===")
print(df.head(10))

print("\n=== Key Frequency Samples ===")
for f in [20, 100, 1000, 5000, 8000, 10000, 15000, 20000]:
    row = df.iloc[(df['frequency'] - f).abs().argsort()[:1]]
    print(f"Freq: {f:5d} Hz | Error: {row['error_db'].values[0]:+.4f} dB")
