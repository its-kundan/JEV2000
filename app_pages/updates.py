from pathlib import Path

import streamlit as st

from src.decision_model import active_version
from src.decision_schema import Destination, Intent
from src.learning_data import (STORE, import_examples, make_example, plan_update, publish_update, slug)
from src.learning_feedback import read_feedback, review_feedback
from src.learning_ui import choose_dataset, dataset, examples, get_run, jobs, show_logs, training_controls

st.title("Model Learning & Data Updates")
with st.expander("Review support engineer feedback"):
    pending = {row["feedback_id"]: row for row in read_feedback(STORE) if row["status"] == "pending"}
    if not pending:
        st.caption("No pending feedback.")
    else:
        feedback_id = st.selectbox("Pending correction", list(pending),
                                   format_func=lambda key: pending[key]["ticket_id"])
        entry = pending[feedback_id]
        st.text(entry["state"]["customer_message"])
        st.text(f"{entry['original_destination'] or 'Human review'} → {entry['destination_id'] or 'Human review'}")
        st.text(entry["reason"])
        actions = st.columns(2)
        if actions[0].button("Approve for training", disabled=not entry["destination_id"]):
            review_feedback(STORE, feedback_id, "approved")
            st.rerun()
        if actions[1].button("Reject feedback"):
            review_feedback(STORE, feedback_id, "rejected")
            st.rerun()

active = active_version()
if active:
    parent = STORE / "datasets" / get_run(active)["dataset_version"]
    st.caption(f"Starting from active model {active} and dataset {parent.name}.")
else:
    parent = choose_dataset("Parent dataset")
    st.info("Activate an initial model before training an update.")
catalog, _, _ = dataset(parent)
st.subheader("1. Select the update intent")
intents = list(Intent)
requested = st.session_state.pop("requested_intent", None)
if requested:
    st.session_state["update_intent"] = Intent(requested)
intent = st.selectbox("Update intent", intents, key="update_intent")

st.subheader("2. Select or define the taxonomy")
categories = {row.category_name: row for row in catalog.values()}
if intent == Intent.CATEGORY:
    category = st.text_input("New category name")
    category_description = st.text_area("Category description")
    category_id = slug(category)
else:
    category = st.selectbox("Existing category", sorted(categories))
    category_id = categories[category].category_id
    category_description = categories[category].category_description
subcategories = {row.subcategory_name: row.subcategory_id for row in catalog.values() if row.category_id == category_id}
if intent == Intent.SUBCATEGORY:
    subcategory = st.text_input("New subcategory name")
elif intent == Intent.CATEGORY:
    subcategory = None
else:
    subcategory = st.selectbox("Existing subcategory", sorted(subcategories))

st.subheader("3. Select or define routing destinations")
adding = intent in {Intent.CATEGORY, Intent.SUBCATEGORY, Intent.DESTINATION}
new = []
try:
    if adding:
        count = st.number_input("Number of new destinations", 1, 20, value=1)
        for index in range(count):
            with st.container(border=True):
                name = st.text_input("Subcategory name", key=f"subcategory_{index}") if intent == Intent.CATEGORY else subcategory
                team = st.text_input("Team name", key=f"team_{index}")
                description = st.text_input("Routing description", key=f"description_{index}")
                cols = st.columns(2)
                product = cols[0].text_input("Product scope (optional)", key=f"product_{index}").strip() or None
                region = cols[1].text_input("Region scope (optional)", key=f"region_{index}").strip() or None
                if category.strip() and category_description.strip() and name and name.strip() and team.strip() and description.strip():
                    sub_id = subcategories.get(name, f"{category_id}-{slug(name)}")
                    key = "-".join(filter(None, (sub_id, slug(team), slug(product or ""), slug(region or ""))))
                    new.append(Destination(destination_id=key, category_id=category_id, category_name=category,
                                           category_description=category_description, subcategory_id=sub_id,
                                           subcategory_name=name, team_name=team, description=description,
                                           product=product, region=region))
                    st.caption(f"Destination ID · {key}")
        target_ids = [row.destination_id for row in new]
    else:
        options = [key for key, row in catalog.items() if row.active_status
                   and row.category_id == category_id and row.subcategory_name == subcategory]
        target_ids = st.multiselect("Destinations", options, format_func=lambda key: f"{catalog[key].team_name} · {key}")
except ValueError as error:
    st.error(str(error))
    st.stop()

st.subheader("4. Add labeled examples")
st.caption("Use separate wording for train, validation and test. Keep paraphrases from the same source together. Send ambiguous or multi-intent tickets for human review.")
available = {**catalog, **{row.destination_id: row for row in new}}
if not target_ids or adding and len(new) != count:
    st.info("Complete the taxonomy and select or define the destinations.")
    st.stop()
mode = st.radio("Input format", ("Manual entry", "CSV or JSONL upload"), horizontal=True)
upload = st.file_uploader("Labeled examples", type=["csv", "jsonl"]) if mode != "Manual entry" else None
if mode == "Manual entry":
    source = st.text_input("Example source", value="Administrator demo examples")
    synthetic = st.checkbox("Synthetic examples", value=True)
    annotation = st.text_input("Annotation note", value="Single intent confirmed by administrator")
    manual = []
    for key in target_ids:
        with st.expander(available[key].team_name, expanded=len(target_ids) == 1):
            st.caption("Enter one ticket per line. Include product and region in each message or supply them in an upload.")
            for split in ("train", "validation", "test"):
                messages = st.text_area(f"{split.title()} messages", key=f"{key}_{split}")
                manual.extend((key, dict(customer_message=line, source=source, synthetic=synthetic,
                                         annotation=annotation, split=split)) for line in messages.splitlines() if line.strip())
else:
    manual = []
    st.caption("CSV columns include customer_message, destination_id, source, synthetic, annotation and split. Region, product and ticket_id are optional. The Dataset Explorer provides CSV and JSONL examples.")

existing_ids = {row.ticket_id for split in ("train", "validation", "test") for row in examples(parent, split)}
approved = {row["feedback_id"]: row for row in read_feedback(STORE)
            if row["status"] == "approved" and row["destination_id"] in target_ids and row["ticket_id"] not in existing_ids}
selected = st.multiselect("Approved feedback to include as training examples", list(approved),
                          format_func=lambda key: approved[key]["ticket_id"]) if approved else []

st.subheader("5. Preview and validate")
if st.button("Validate and preview changes"):
    st.session_state.pop("validated_update", None)
    try:
        if upload:
            records = import_examples(upload.getvalue().decode("utf-8-sig"), Path(upload.name).suffix.lower(),
                                      available, "draft", intent, target_ids[0] if len(target_ids) == 1 else None)
        else:
            records = ([make_example(row, available[key], "draft", intent) for key, row in manual]
                       if mode == "Manual entry" else [])
        for key in selected:
            item = approved[key]
            records.append(make_example(
                dict(**item["state"], ticket_id=item["ticket_id"], source="Approved engineer feedback",
                     synthetic=False, annotation=item["reason"], split="train"),
                available[item["destination_id"]], "draft", intent))
        _, _, summary = plan_update(parent, intent, target_ids, new, records)
        st.session_state["validated_update"] = (parent, intent, target_ids, new, records, summary)
    except (KeyError, ValueError) as error:
        st.error(f"Validation failed. {error}")

if preview := st.session_state.get("validated_update"):
    checked_parent, checked_intent, checked_ids, checked_new, records, summary = preview
    if (parent, intent, target_ids, new) != (checked_parent, checked_intent, checked_ids, checked_new):
        st.info("Validate again after changing the intent or taxonomy.")
        st.stop()
    st.dataframe([dict(message=row.state.customer_message, destination=row.response.destination_id,
                       split=row.split, source=row.source) for row in records],
                 hide_index=True, alt="Validated examples that will be included in the dataset.")
    st.subheader("6. Review the dataset and label changes")
    st.json({**summary, "new_dataset": "Assigned at publication"})
    if new:
        previous = summary["previous_destinations"]
        st.dataframe([dict(destination_id=row.destination_id, output_index=previous + index)
                      for index, row in enumerate(new)], hide_index=True, alt="Output indices appended to the registry.")
    st.caption("Publishing saves the exact preview above as a new immutable dataset version.")
    if st.button("Publish dataset version", type="primary"):
        try:
            path = publish_update(parent, intent, target_ids, new, records)
            st.session_state["published_update"] = (path, active)
            st.session_state.pop("validated_update", None)
            st.rerun()
        except ValueError as error:
            st.error(str(error))

if published := st.session_state.get("published_update"):
    path, parent_model = published
    st.success(f"Published dataset {path.name} from {dataset(path)[2]['parent']}.")
    st.subheader("7. Configure fine-tuning")
    settings, device = training_controls()
    st.subheader("8. Start training")
    if st.button("Start update training", type="primary", disabled=not parent_model):
        try:
            jobs().start(path, settings, device, parent_model)
        except ValueError as error:
            st.error(str(error))
    show_logs()
    st.subheader("9. Evaluate the candidate")
    st.page_link("app_pages/evaluation.py", label="Open Model Evaluation")
    st.subheader("10. Approve and activate")
    st.page_link("app_pages/versions.py", label="Open Model Versions")
