# Attendance to Marks Predictor

A simple linear regression app that predicts a student's final marks from the hours they attended.

**Live demo:** https://YOUR-USERNAME.github.io/attendance-marks-predictor/

## What it does

The app is a single static page with four sections:

- **Predict:** enter hours attended and get a predicted mark, a grade band and a likely range. You can also work backwards from a target mark to the hours needed.
- **Explore data:** see the cleaning steps, summary statistics and a browsable table of the cleaned rows.
- **Model:** see the regression equation, accuracy (R² and typical error) and a test on students the model hasn't seen.
- **Batch:** paste a list of attendance hours and get predictions for all of them at once.

The regression is fitted in the browser from the cleaned data, so there is no backend.

## Data cleaning

`clean_data.py` takes the raw dataset (1,000 rows) and:

1. drops missing values and duplicate rows (none found)
2. checks marks are between 0 and 100 (all are)
3. removes 8 outliers, points whose residual falls outside 1.5 × IQR
4. saves 992 clean rows to `data/Study_vs_Score_cleaned.csv`

## Model

```
marks = 41.0 + 0.490 × hours
```

- R² is about 0.81, so attendance explains about 81% of the variation in marks.
- A typical prediction is off by about 5 marks.
- Each extra 10 hours adds roughly 5 marks.
- Predictions are only reliable between 10 and 80 hours, the range the data covers.
- Correlation does not prove cause.

## Project structure

```
attendance-marks-predictor/
├── index.html          # the app
├── clean_data.py       # data cleaning script
├── requirements.txt    # pandas, numpy
└── data/
    ├── Study_vs_Score_data.csv      # raw data
    └── Study_vs_Score_cleaned.csv   # cleaned data
```

## Run it

Open `index.html` in a browser. The page loads its fonts from Google Fonts, so it needs an internet connection.

To re-run the cleaning:

```bash
pip install -r requirements.txt
python clean_data.py
```

## Tech

HTML, CSS and vanilla JavaScript for the app. Python (pandas, numpy) for cleaning.
