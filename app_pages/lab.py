import streamlit as st

from src.decision_model import active_version
from src.learning_data import STORE, version_paths
from src.learning_ui import choose_dataset, dataset, get_run, jobs, show_logs, training_controls
from src.router_config import DISTILBERT

st.title("Fine-Tuning Lab")
st.write(f"Active model · {active_version() or 'Awaiting activation'}")
path = choose_dataset("Training dataset")
_, labels, manifest = dataset(path)
parents = [item.name for item in version_paths(STORE / "models")
           if get_run(item.name)["dataset_version"] == manifest["parent"] and not get_run(item.name)["smoke"]]
parent = st.selectbox("Parent checkpoint", parents) if manifest["parent"] else None
use_legacy = False
if not manifest["parent"] and DISTILBERT.exists():
    use_legacy = st.checkbox("Warm-start from the existing department-trained DistilBERT encoder", value=True)
st.write(f"Classification head · {len(labels):,} output labels")
settings, device = training_controls(initial=not manifest["parent"])
if st.button("Start training", type="primary", disabled=bool(manifest["parent"] and not parent)):
    try:
        jobs().start(path, settings, device, parent, str(DISTILBERT) if use_legacy else None)
    except ValueError as error:
        st.error(str(error))
show_logs()
versions = [item.name for item in version_paths(STORE / "models")[::-1]]
if versions:
    version = st.selectbox("Inspect checkpoint", versions)
    run = get_run(version)
    st.write({key: run[key] for key in ("dataset_version", "parent_model", "training_seconds", "trainable_parameters",
                                       "frozen_parameters", "training_records", "replay_records", "device", "head_size")})
    st.dataframe(run["history"], hide_index=True, alt="Training and validation metrics for each epoch.")
