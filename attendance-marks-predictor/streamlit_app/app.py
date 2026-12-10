"""Attendance -> Marks predictor (Streamlit). Run: streamlit run streamlit_app/app.py"""
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Attendance → Marks", page_icon="📈")

DATA = Path(__file__).resolve().parent.parent / "data" / "Study_vs_Score_cleaned.csv"


@st.cache_data
def load():
    return pd.read_csv(DATA)


df = load()
x = df["Attendance_Hours"].to_numpy()
y = df["Final_Marks"].to_numpy()


def fit(xs, ys):
    slope, intercept = np.polyfit(xs, ys, 1)
    return intercept, slope


def score(a, b, xs, ys):
    res = ys - (a + b * xs)
    r2 = 1 - (res**2).sum() / ((ys - ys.mean()) ** 2).sum()
    rmse = np.sqrt((res**2).sum() / (len(xs) - 2))
    return r2, rmse


a, b = fit(x, y)
r2, rmse = score(a, b, x, y)
half = 1.96 * rmse


def predict(h):
    return float(min(100, a + b * h))


def grade(p):
    return "Distinction" if p >= 75 else "Merit" if p >= 60 else "Pass" if p >= 50 else "Needs support"


st.title("📈 Attendance → Marks")
page = st.sidebar.radio("Page", ["Predict", "Explore data", "Model", "Batch"])
st.sidebar.caption(f"Linear regression on {len(df)} cleaned students.")

# ---------------------------------------------------------------- Predict
if page == "Predict":
    st.subheader("How many marks will attendance earn?")
    h = st.number_input("Hours attended", 0.0, 120.0, 45.0, 0.5)
    p = predict(h)
    pct = (y < p).mean() * 100

    c1, c2 = st.columns(2)
    c1.metric("Predicted final mark", f"{p:.1f} / 100")
    c2.metric("Grade band", grade(p))
    st.write(
        f"Most students like this score between **{max(0, p - half):.0f}** and "
        f"**{min(100, p + half):.0f}**. That is higher than about **{pct:.0f}%** of students in the data."
    )
    if h < 10 or h > 80:
        st.warning("This is outside the 10 to 80 hours the model learned from, so treat it as a rough guess.")

    base = alt.Chart(df).mark_circle(size=25, opacity=0.45, color="#1f8a8a").encode(
        x=alt.X("Attendance_Hours", title="Hours attended", scale=alt.Scale(zero=False)),
        y=alt.Y("Final_Marks", title="Final marks", scale=alt.Scale(zero=False)),
    )
    line_df = pd.DataFrame({"h": [x.min(), x.max()]})
    line_df["m"] = a + b * line_df["h"]
    line = alt.Chart(line_df).mark_line(color="#ff8c42", size=3).encode(x="h", y="m")
    dot = alt.Chart(pd.DataFrame({"h": [h], "m": [p]})).mark_point(
        filled=True, size=200, color="#e63946", stroke="white", strokeWidth=2
    ).encode(x="h", y="m")
    st.altair_chart(base + line + dot, width="stretch")
    st.caption("Each dot is a student. The orange line is the model and the red dot is your prediction.")

    st.divider()
    t = st.number_input("Working backwards: I want to score", 35, 100, 75)
    need = (t - a) / b
    if need < 10:
        st.info("About 10 hours or fewer would do.")
    elif need > 80:
        st.warning(f"That needs about {need:.0f} hours, beyond the data.")
    else:
        st.success(f"Attend about {need:.0f} hours.")

# ---------------------------------------------------------------- Explore
elif page == "Explore data":
    st.subheader("Explore the data")
    st.markdown("**Cleaning steps**")
    cols = st.columns(5)
    for col, (v, l) in zip(cols, [("1,000", "rows loaded"), ("0", "missing / duplicate"), ("0", "invalid marks"),
                                  ("8", "outliers removed"), ("992", "clean rows")]):
        col.metric(l, v)
    st.caption("Outliers are points far off the trend (beyond 1.5 × IQR of the regression residuals).")

    st.markdown("**Summary statistics**")
    st.dataframe(df.describe().T.round(1), width="stretch")

    st.markdown("**Browse the rows**")
    view = df.copy()
    view["Predicted"] = (a + b * view["Attendance_Hours"]).round(1)
    view["Gap"] = (view["Final_Marks"] - view["Predicted"]).round(1)
    st.dataframe(view, width="stretch", height=320)

# ---------------------------------------------------------------- Model
elif page == "Model":
    st.subheader("How good is the model?")
    st.code(f"marks = {a:.1f} + {b:.3f} × hours")
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", f"{r2 * 100:.0f}%", help="Share of the variation in marks explained by attendance")
    c2.metric("Typical error", f"±{rmse:.1f} marks")
    c3.metric("Per extra 10 hours", f"+{b * 10:.1f} marks")

    st.markdown("**Tested on students it hasn’t seen**")
    st.caption("The line is fitted on 80% of the students and scored on the other 20%.")
    test = np.arange(len(x)) % 5 == 0
    a2, b2 = fit(x[~test], y[~test])
    r_tr, e_tr = score(a2, b2, x[~test], y[~test])
    r_te, e_te = score(a2, b2, x[test], y[test])
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("R² training", f"{r_tr * 100:.0f}%")
    d2.metric("R² unseen", f"{r_te * 100:.0f}%")
    d3.metric("Error training", f"±{e_tr:.1f}")
    d4.metric("Error unseen", f"±{e_te:.1f}")

    st.info(
        "Attendance is a strong guide to marks, but not the whole story. Two students with the same hours "
        "can still differ by about 5 marks either way. Correlation does not prove cause."
    )

# ---------------------------------------------------------------- Batch
else:
    st.subheader("Predict for many students")
    raw = st.text_area("Hours attended (commas, spaces or new lines)", "12, 25, 38, 45, 52, 60, 72, 80")
    nums = [float(v) for v in re.split(r"[\s,;]+", raw.strip()) if re.fullmatch(r"\d+(\.\d+)?", v)]
    if not nums:
        st.info("Enter at least one number of hours above.")
    else:
        out = pd.DataFrame({"Hours": nums})
        out["Predicted"] = [round(predict(v), 1) for v in nums]
        out["Likely range"] = [f"{max(0, predict(v) - half):.0f} to {min(100, predict(v) + half):.0f}" for v in nums]
        out["Band"] = [grade(predict(v)) for v in nums]
        st.dataframe(out, width="stretch", hide_index=True)
        if any(v < 10 or v > 80 for v in nums):
            st.caption("Some inputs are outside the 10 to 80 hour range of the data.")
        st.download_button("Download as CSV", out.to_csv(index=False), "predictions.csv", "text/csv")
        st.caption("Bands are illustrative: 75+ Distinction, 60 to 74 Merit, 50 to 59 Pass, below 50 Needs support.")
