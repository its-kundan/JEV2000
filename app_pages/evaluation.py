import pandas as pd
import streamlit as st

from src.learning_ui import choose_model, get_run

st.title("Model Evaluation")
run = get_run(choose_model())
if run["smoke"]:
    st.warning("Smoke test checkpoint with restricted training or evaluation.")
evaluations = {key: value for key, value in run["evaluation"].items() if value}
fields = ("examples", "category_accuracy", "subcategory_accuracy", "destination_accuracy", "macro_f1",
          "top_k_accuracy", "median_ms", "p95_ms", "review_rate", "routed_accuracy", "unsupported_gold_examples")
names = dict(old="Candidate · Existing cohort", update="Candidate · Update cohort",
             parent_old="Parent · Existing cohort", parent_update="Parent · Update cohort",
             overall="Candidate · Overall")
st.dataframe([{"Cohort": names[key], **{field: row.get(field) for field in fields}}
              for key, row in evaluations.items()], hide_index=True, alt="Metrics on matched held-out cohorts.")
if evaluations.get("parent_old"):
    delta = evaluations["old"]["destination_accuracy"] - evaluations["parent_old"]["destination_accuracy"]
    st.write(f"Existing-cohort destination accuracy change · {delta * 100:+.2f} percentage points")
if (evaluations.get("parent_update") or {}).get("unsupported_gold_examples"):
    st.info("Some update-cohort destinations were outside the parent model's label space. "
            "Those examples count as missed predictions. Calibration uses only supported labels.")
cohort = st.selectbox("Inspect cohort", [key for key in evaluations if "decisions" in evaluations[key]],
                      format_func=names.get)
selected = evaluations[cohort]
decisions = pd.DataFrame(selected["decisions"])
st.subheader("Category confusion matrix")
st.dataframe(pd.crosstab(decisions.actual_category, decisions.predicted_category),
             alt="Counts by actual and predicted category.")
category = st.selectbox("Actual category", sorted(decisions.actual_category.unique()), index=None)
if category:
    subset = decisions[decisions.actual_category == category]
    st.subheader("Subcategory analysis")
    st.dataframe(pd.crosstab(subset.actual_subcategory, subset.predicted_subcategory),
                 alt="Subcategory prediction counts for the selected category.")
target = st.selectbox("Inspect destination errors", sorted(decisions.actual.unique()), index=None)
if target:
    st.dataframe(decisions[(decisions.actual == target) & (decisions.predicted != target)],
                 hide_index=True, alt="Incorrect predictions for the selected destination.")
st.subheader("Most frequently confused destinations")
st.dataframe(selected["confusions"][:30], hide_index=True, alt="Largest destination-level confusion counts.")
st.subheader("Per-destination performance")
st.dataframe(pd.DataFrame.from_dict(selected["per_class"], orient="index"), alt="Precision, recall, F1 and support.")
