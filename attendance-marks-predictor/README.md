# Attendance to marks predictor

A small linear regression app that predicts a student's final marks from the hours they attended.

The app is a single static page (`index.html`) with four pages: **Predict**, **Explore data**, **Model** and **Batch**. The regression is fitted in the browser from the cleaned data, so there is no backend.

## Data cleaning

`clean_data.py` takes the raw file (1,000 rows) and:

1. drops missing values and duplicates (none found)
2. checks marks are between 0 and 100 (all are)
3. removes 8 outliers, points whose residual falls outside 1.5 x IQR
4. saves 992 clean rows to `data/Study_vs_Score_cleaned.csv`

```bash
pip install -r requirements.txt
python clean_data.py
```

## Model

`marks = 41.0 + 0.490 x hours`, with R2 of about 0.81 and a typical error of about 5 marks. Predictions are only reliable for 10 to 80 hours, the range the data covers.

## Run it

Open `index.html` in a browser, or host it free with GitHub Pages (Settings > Pages > deploy from the `main` branch, root folder).
