"""Clean the raw dataset and print the linear regression fit.

Usage: python clean_data.py
Needs: pandas, numpy
"""
import numpy as np
import pandas as pd

RAW = "data/Study_vs_Score_data.csv"
OUT = "data/Study_vs_Score_cleaned.csv"

df = pd.read_csv(RAW)
df.columns = [c.strip() for c in df.columns]
print(f"Loaded {len(df)} rows")

df = df.dropna().drop_duplicates()
df = df[df["Final_Marks"].between(0, 100) & (df["Attendance_Hours"] >= 0)]

# Fit a line, then drop points whose residual is an outlier (1.5 x IQR rule)
x, y = df["Attendance_Hours"].values, df["Final_Marks"].values
slope, intercept = np.polyfit(x, y, 1)
res = y - (intercept + slope * x)
q1, q3 = np.percentile(res, [25, 75])
iqr = q3 - q1
keep = (res >= q1 - 1.5 * iqr) & (res <= q3 + 1.5 * iqr)
print(f"Removed {(~keep).sum()} outliers")
df = df[keep].round(2)
df.to_csv(OUT, index=False)
print(f"Saved {len(df)} clean rows to {OUT}")

# Final model on the cleaned data
x, y = df["Attendance_Hours"].values, df["Final_Marks"].values
slope, intercept = np.polyfit(x, y, 1)
r2 = 1 - ((y - (intercept + slope * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print(f"marks = {intercept:.1f} + {slope:.3f} x hours   (R2 = {r2:.2f})")
