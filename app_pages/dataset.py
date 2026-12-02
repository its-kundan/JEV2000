import csv
import io
from collections import Counter

import pandas as pd
import streamlit as st

from src.learning_ui import choose_dataset, dataset, examples

st.title("Dataset Explorer")
path = choose_dataset()
catalog, labels, run = dataset(path)
splits = {split: examples(path, split) for split in ("train", "validation", "test")}
counts = {split: Counter(row.response.destination_id for row in rows) for split, rows in splits.items()}
st.write(f"{len(splits['train']):,} training examples across {len(counts['train']):,} of {len(labels):,} configured destinations.")
st.write(f"{len(counts['test']):,} destinations represented in the held-out test set.")
st.caption("Predictable destinations are the output labels in the selected checkpoint. Model Versions shows each checkpoint's label count.")
coverage = pd.DataFrame([dict(destination_id=key, category=target.category_name,
                              **{split: count[key] for split, count in counts.items()})
                         for key, target in catalog.items()])
st.bar_chart(coverage.groupby("category")["train"].sum(), alt="Training examples by category.")
minimum = st.number_input("Training support threshold", 1, 1000, 3)
st.caption(f"{int((coverage.train < minimum).sum()):,} destinations have fewer than {minimum} training records.")
gaps = st.checkbox("Show only destinations with low training support or no test coverage")
st.dataframe(coverage[(coverage.train < minimum) | (coverage.test == 0)] if gaps else coverage,
             hide_index=True, alt="Per-destination coverage by split.")
split = st.selectbox("Inspect split", list(splits))
rows = splits[split]
st.write(dict(Counter(f"{'Synthetic' if row.synthetic else 'Historical'} · {row.source}" for row in rows)))
if run.get("excluded"):
    st.write({"Initial exclusions": run["excluded"]})
if rows:
    st.json(rows[0].model_dump(mode="json"))
    st.download_button("Download JSONL", (path / f"{split}.jsonl").read_bytes(), file_name=f"{split}.jsonl")
    stream = io.StringIO()
    fields = ["ticket_id", "customer_message", "region", "product", "destination_id", "source",
              "synthetic", "annotation", "split", "dataset_version", "update_intent"]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(ticket_id=row.ticket_id, **row.state.model_dump(),
                             destination_id=row.response.destination_id, source=row.source, synthetic=row.synthetic,
                             annotation=row.annotation, split=row.split, dataset_version=row.dataset_version,
                             update_intent=row.update_intent))
    st.download_button("Download CSV", stream.getvalue(), file_name=f"{split}.csv")
