"""Shared Streamlit controls and local training process management."""

import subprocess
import sys
import threading
from uuid import uuid4

import streamlit as st
from filelock import FileLock

from data.generate_destinations import PRODUCTS, REGIONS
from src.common import ROOT
from src.decision_model import DecisionModel, active_version
from src.learning_data import STORE, initialize, load_examples, load_snapshot, version_paths
from src.router_config import CONFIG
from src.train_decision import TrainingConfig


@st.cache_resource(max_entries=1)
def cached_model(version):
    return DecisionModel(STORE / "models" / version)


@st.cache_data
def dataset(path):
    return load_snapshot(path)


@st.cache_data
def examples(path, split):
    return load_examples(path, split)


def choose_dataset(label="Dataset version"):
    try:
        initialize()
    except FileNotFoundError:
        st.info("Generate the initial tickets with `python -m data.generate_tickets`.")
        st.stop()
    paths = version_paths(STORE / "datasets")[::-1]
    return st.selectbox(label, paths, format_func=lambda path: path.name)


def ticket_form(engineer=False):
    version = active_version()
    with st.form("route_ticket"):
        message = st.text_area("Customer message", height=150, max_chars=12000, key="customer_message")
        if version:
            model_catalog, _, _ = dataset(STORE / "datasets" / get_run(version)["dataset_version"])
            region_options = sorted({*REGIONS, *(row.region for row in model_catalog.values() if row.region)})
            product_options = sorted({*PRODUCTS, *(row.product for row in model_catalog.values() if row.product)})
        else:
            region_options, product_options = REGIONS, PRODUCTS
        with st.expander("Product and region"):
            cols = st.columns(2)
            product = cols[0].selectbox("Product", product_options, index=None)
            region = cols[1].selectbox("Region", region_options, index=None)
        submitted = st.form_submit_button("Route Ticket", type="primary")
    key = "engineer_decision" if engineer else "business_decision"
    if submitted:
        st.session_state.pop(key, None)
        if not message.strip():
            st.error("Enter a customer message.")
        elif not version:
            st.info("Routing becomes available when an administrator activates a trained checkpoint.")
        else:
            try:
                with st.spinner("Routing ticket…"):
                    router = cached_model(version)
                    result, alternatives = router.route(message, product=product, region=region,
                                                        threshold=CONFIG["confidence_threshold"], k=CONFIG["top_k"])
                st.session_state[key] = (version, message, product, region, result, alternatives)
            except (OSError, ValueError) as error:
                st.error(f"The ticket could not be routed. {error}")
    saved = st.session_state.get(key)
    if saved and saved[0] == version:
        return saved
    return None


@st.cache_data
def get_run(version):
    from src.common import load_json

    return load_json(STORE / "models" / version / "run.json")


def show_result(result):
    with st.container(border=True):
        st.subheader("Routing result")
        if result.requires_human_review:
            st.warning(result.review_reason, title="Human review required")
        else:
            st.success("Recommended")
            st.markdown("**Category**")
            st.text(result.category)
            st.markdown("**Subcategory**")
            st.text(result.subcategory)
            st.markdown("**Assigned team**")
            st.text(result.assigned_team)
            st.caption(f"Destination ID · {result.destination_id}")


def training_controls(initial=False):
    with st.expander("Training configuration", expanded=True):
        columns = st.columns(3)
        epochs = columns[0].number_input("Epochs", 1, 100, 35 if initial else 3)
        lr = columns[1].number_input("Learning rate", .000001, 1., .001 if initial else .0003, format="%.6f")
        batch_size = columns[2].number_input("Batch size", 1, 256, 64 if initial else 32)
        replay = columns[0].number_input("Historical examples per new example", 0., 1000., 20.)
        max_length = columns[1].number_input("Maximum sequence length", 16, 512, 64)
        frozen = columns[2].number_input("Frozen encoder layers", 0, 6, 6)
        patience = columns[0].number_input("Early stopping patience (0 to disable)", 0, 100, 8 if initial else 2)
        new_weight = columns[2].number_input("Weight for each new training example", 1., 100., 8.)
        device = columns[1].selectbox("Device", ("auto", "cpu", "mps", "cuda"))
    return TrainingConfig(epochs=epochs, lr=lr, batch_size=batch_size, replay_ratio=replay,
                          max_length=max_length, freeze_layers=frozen, patience=patience, new_example_weight=new_weight), device


class TrainingJobs:
    def __init__(self):
        self.guard = threading.Lock()
        self.process = None

    def start(self, path, config, device, parent=None, source=None, store=STORE):
        with self.guard:
            if (self.process and self.process.poll() is None) or training_locked(store):
                raise ValueError("A local training job is already running.")
            logs = store / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            log = logs / f"{uuid4().hex}.log"
            args = [sys.executable, "-u", "-m", "src.train_decision", "--store", str(store),
                    "--dataset", path.name, "--config", config.model_dump_json(), "--device", device]
            if parent:
                args.extend(("--parent", parent))
            if source:
                args.extend(("--source", source))
            with log.open("wb") as output:
                self.process = subprocess.Popen(args, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            return log


def training_locked(store=STORE):
    from filelock import Timeout

    try:
        with FileLock(store / ".training.lock", timeout=0):
            return False
    except Timeout:
        return True


@st.cache_resource
def jobs():
    return TrainingJobs()


@st.fragment(run_every="5s")
def show_logs():
    process = jobs().process
    if (process is not None and process.poll() is None) or training_locked():
        st.info("Training is running.")
    elif process is not None:
        code = process.poll()
        if code == 0:
            st.success("Training finished. Open Model Evaluation to review the candidate.")
        else:
            st.error(f"Training exited with code {code}.")
    logs = list((STORE / "logs").glob("*.log"))
    if logs:
        latest = max(logs, key=lambda item: item.stat().st_mtime)
        with latest.open("rb") as stream:
            stream.seek(max(0, latest.stat().st_size - 16000))
            st.code(stream.read().decode(errors="replace"), language="text")


def choose_model(label="Model version"):
    paths = version_paths(STORE / "models")[::-1]
    if not paths:
        st.info("Train a local checkpoint in the Fine-Tuning Lab.")
        st.stop()
    return st.selectbox(label, [path.name for path in paths])
