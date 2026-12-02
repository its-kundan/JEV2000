import streamlit as st

from src.decision_model import activate, active_version
from src.learning_data import STORE, version_paths
from src.learning_ui import choose_model, dataset, get_run

st.title("Model Versions")
active = active_version()
st.write(f"Active model · {active or 'Awaiting activation'}")
version = choose_model("Inspect checkpoint")
rows = []
for path in version_paths(STORE / "models")[::-1]:
    run = get_run(path.name)
    metrics = run["evaluation"]
    rows.append(dict(version=path.name, dataset=run["dataset_version"], parent=run["parent_model"],
                     intent=run["update_intent"], output_classes=run["head_size"], smoke=run["smoke"],
                     old_accuracy=metrics["old"]["destination_accuracy"],
                     update_accuracy=metrics["update"]["destination_accuracy"] if metrics["update"] else None))
st.dataframe(rows, hide_index=True, alt="Version history, lineage and evaluation scores.")
run = get_run(version)
st.json(dataset(STORE / "datasets" / run["dataset_version"])[2])
st.caption(f"Created {run['created_at']}")
if version != active:
    rollback = bool(active and int(version[1:]) < int(active[1:]))
    label = "Roll back to this version" if rollback else "Approve and activate candidate"
    if st.button(label, type="primary", disabled=run["smoke"]):
        try:
            activate(STORE, version)
            st.rerun()
        except (ValueError, OSError) as error:
            st.error(str(error))
