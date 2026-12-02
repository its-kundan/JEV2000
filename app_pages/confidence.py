import altair as alt
import pandas as pd
import streamlit as st

from src.learning_ui import choose_model, get_run

st.title("Confidence & Anomaly Analysis")
st.caption("Validation temperature scaling adjusts softmax scores. A confidence threshold can flag uncertainty, "
           "and unfamiliar or ambiguous requests can still receive high scores.")
run = get_run(choose_model())
cohorts = {key: row for key, row in run["evaluation"].items() if row and row.get("calibration")}
selected = st.selectbox("Held-out cohort", list(cohorts))
if selected:
    row = cohorts[selected]
    reliability = pd.DataFrame(row["calibration"]["reliability"])
    st.metric("Expected calibration error", f"{row['calibration']['ece']:.1%}")
    st.subheader("Reliability diagram")
    observed = alt.Chart(reliability).mark_line(point=True).encode(
        x=alt.X("confidence:Q", scale=alt.Scale(domain=[0, 1])), y="accuracy:Q", tooltip=["count", "confidence", "accuracy"])
    ideal = alt.Chart(pd.DataFrame({"confidence": [0, 1], "accuracy": [0, 1]})).mark_line(
        color="gray", strokeDash=[4, 4]).encode(x="confidence:Q", y="accuracy:Q")
    st.altair_chart(observed + ideal, alt="Observed accuracy by average confidence compared with the ideal diagonal.")
    st.subheader("Confidence distribution")
    confidence = pd.DataFrame(row["decisions"])
    st.altair_chart(alt.Chart(confidence).mark_bar().encode(
        x=alt.X("confidence:Q", bin=alt.Bin(step=.05)), y="count()"),
        alt="Held-out ticket counts by confidence bin.")
    curve = pd.DataFrame(row["threshold_curve"])
    st.subheader("Coverage and routed accuracy by threshold")
    st.line_chart(curve, x="threshold", y=["coverage", "selective_accuracy"],
                  alt="Coverage and accuracy among automatically routed tickets at each threshold.")
    st.subheader("Coverage versus routed accuracy")
    st.scatter_chart(curve, x="coverage", y="selective_accuracy", color="threshold",
                     alt="Accuracy among automatically routed tickets versus accepted fraction.")
    st.subheader("Uncertainty signals")
    st.caption("Review signals include low maximum confidence, missing product or region, and overlapping queues.")
    st.dataframe(confidence[confidence.review_reason.notna()].sort_values("confidence"),
                 hide_index=True, alt="Held-out tickets flagged for review and their reasons.")
