"""Immutable taxonomy snapshots, canonical examples and intent-aware dataset updates."""

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock

from data.generate_destinations import build_destinations
from data.prepare_dataset import SPLITS, read_tickets
from src.common import ROOT, load_json, write_json
from src.decision_schema import Destination, Example, Intent, Target

STORE = Path(os.environ.get("SUPPORT_ROUTER_STORE", ROOT / "artifacts/learning")).expanduser().resolve()
CATALOG_NAMES = {"Refund": "Refunds", "Subscriptions": "Subscription"}


def slug(value):
    return re.sub(r"[^A-Z0-9]+", "-", value.upper()).strip("-")


def initial_catalog():
    catalog = []
    for row in build_destinations():
        name = CATALOG_NAMES.get(row["department"], row["department"])
        category_id = slug(row["department"])
        catalog.append(Destination(
            destination_id=row["destination_id"], category_id=category_id, category_name=name,
            category_description=f"Customer requests handled by {name}.",
            subcategory_id=f"{category_id}-{slug(row['subcategory'])}", subcategory_name=row["subcategory"],
            team_name=row["team_name"], description=row["description"], active_status=row["active_status"],
            region=row["region"], product=row["product"],
        ))
    return catalog


def catalog_index(catalog):
    items = {item.destination_id: item for item in catalog}
    if len(items) != len(catalog):
        raise ValueError("Destination IDs must be unique.")
    categories, category_names, subcategories, subcategory_names, scopes = {}, {}, {}, {}, set()
    for item in catalog:
        category = (item.category_name, item.category_description)
        subcategory = (item.category_id, item.subcategory_name)
        scope = (item.subcategory_id, (item.product or "").casefold(), (item.region or "").casefold())
        if (categories.setdefault(item.category_id, category) != category
                or category_names.setdefault(item.category_name.casefold(), item.category_id) != item.category_id
                or subcategories.setdefault(item.subcategory_id, subcategory) != subcategory
                or subcategory_names.setdefault((item.category_id, item.subcategory_name.casefold()),
                                                item.subcategory_id) != item.subcategory_id
                or (item.active_status and scope in scopes)):
            raise ValueError("Inconsistent taxonomy or duplicate product/region scope within a subcategory.")
        if item.active_status:
            scopes.add(scope)
    return items


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def example_key(example):
    state = example.state
    return (normalized(state.customer_message), normalized(state.region or ""), normalized(state.product or ""))


def make_example(row, destination, version, intent):
    return Example(
        ticket_id=row.get("ticket_id") or f"TICKET-{uuid4().hex}",
        state=dict(customer_message=row["customer_message"], region=row.get("region") or None,
                   product=row.get("product") or None),
        questions=[dict(choices=[dict(id=destination.destination_id, selected=True)], catalog_version=version)],
        response=Target.from_destination(destination), source=row["source"], synthetic=row["synthetic"],
        dataset_version=version, annotation=row["annotation"], update_intent=intent, split=row["split"],
    )


def import_examples(raw, extension, catalog, version, intent, default_destination=None):
    records = []
    if extension == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each JSONL line must be an object.")
            record = Example.model_validate({**row, "dataset_version": version, "update_intent": intent})
            records.append(record)
    elif extension == ".csv":
        for row in csv.DictReader(io.StringIO(raw.removeprefix("\ufeff"))):
            destination_id = row.get("destination_id") or default_destination
            if destination_id not in catalog:
                raise ValueError(f"Unknown destination {destination_id!r}.")
            synthetic = (row.get("synthetic") or "").strip().lower()
            if synthetic not in {"true", "false"}:
                raise ValueError("CSV synthetic must be true or false.")
            row["synthetic"] = synthetic == "true"
            records.append(make_example(row, catalog[destination_id], version, intent))
    else:
        raise ValueError("Upload CSV or JSONL.")
    return records


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def version_paths(folder):
    return sorted((path for path in folder.glob("v*") if path.is_dir() and re.fullmatch(r"v\d{3,}", path.name)),
                  key=lambda path: int(path.name[1:]))


def snapshot_digest(path):
    digest = hashlib.sha256()
    for file in ("catalog.json", "labels.json", "manifest.json", *(f"{split}.jsonl" for split in SPLITS)):
        digest.update((path / file).read_bytes())
    return digest.hexdigest()


def load_snapshot(path):
    catalog = catalog_index([Destination.model_validate(row) for row in load_json(path / "catalog.json")])
    labels = load_json(path / "labels.json")
    if list(labels) != list(catalog) or list(labels.values()) != list(range(len(catalog))):
        raise ValueError("Snapshot catalog and label registry disagree.")
    return catalog, labels, load_json(path / "manifest.json")


def load_examples(path, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}.")
    with (path / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [Example.model_validate_json(line) for line in stream]


def _publish(path, catalog, examples, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.mkdir()
        write_json(staged / "catalog.json", [item.model_dump(mode="json") for item in catalog.values()])
        write_json(staged / "labels.json", {key: i for i, key in enumerate(catalog)})
        write_json(staged / "manifest.json", {"created_at": timestamp(), **metadata})
        partitions = {split: [] for split in SPLITS}
        for example in examples:
            partitions[example.split].append(example.model_dump_json())
        for split, rows in partitions.items():
            (staged / f"{split}.jsonl").write_text("".join(row + "\n" for row in rows), encoding="utf-8")
        staged.rename(path)
    return path


def initialize(store=STORE):
    folder = store / "datasets"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / ".publish.lock", timeout=30):
        path = folder / "v001"
        if path.exists():
            return path
        catalog = catalog_index(initial_catalog())
        examples, seen = [], set()
        excluded = Counter()
        for split in SPLITS:
            for row in read_tickets(split).to_dict("records"):
                if row["requires_human_review"]:
                    excluded["multi-intent or unclear"] += 1
                    continue
                record = make_example(dict(
                    ticket_id=row["ticket_id"], customer_message=row["ticket_text"], source="Existing synthetic generator",
                    synthetic=True, annotation=f"Single intent, {row['template_family']}", split=split,
                ), catalog[row["destination_id"]], path.name, "Initial import")
                key = example_key(record)
                if key in seen:
                    excluded["normalized duplicate"] += 1
                    continue
                examples.append(record)
                seen.add(key)
        return _publish(path, catalog, examples, dict(intent="Initial import", parent=None, excluded=dict(excluded)))


def plan_update(parent, intent, target_ids, new_destinations, examples):
    catalog, _, _ = load_snapshot(parent)
    old_destinations = set(catalog)
    target_ids = set(target_ids)
    if not target_ids:
        raise ValueError("Select at least one destination.")
    if set(row.destination_id for row in new_destinations) & old_destinations:
        raise ValueError("New destination IDs are already registered.")
    if intent in {Intent.CATEGORY_EXAMPLES, Intent.SUBCATEGORY_EXAMPLES}:
        if new_destinations or not target_ids <= old_destinations:
            raise ValueError("This intent requires existing destinations.")
    else:
        if target_ids != {row.destination_id for row in new_destinations}:
            raise ValueError("This intent requires newly defined destinations.")
        old_categories = {row.category_id for row in catalog.values()}
        old_subcategories = {row.subcategory_id for row in catalog.values()}
        for row in new_destinations:
            if (row.category_id in old_categories) != (intent != Intent.CATEGORY):
                raise ValueError("Category already exists or is missing for this intent.")
            if (row.subcategory_id in old_subcategories) != (intent == Intent.DESTINATION):
                raise ValueError("Subcategory already exists or is missing for this intent.")
        catalog = catalog_index([*catalog.values(), *new_destinations])
    targets = [catalog[key] for key in target_ids]
    if any(not target.active_status for target in targets):
        raise ValueError("Updates require active target destinations.")
    if len({row.category_id for row in targets}) != 1:
        raise ValueError("Keep each update within one category.")
    if intent not in {Intent.CATEGORY, Intent.CATEGORY_EXAMPLES} and len({row.subcategory_id for row in targets}) != 1:
        raise ValueError("Keep this update within one subcategory.")
    historical = [record for split in SPLITS for record in load_examples(parent, split)]
    keys, ids = {example_key(row) for row in historical}, {row.ticket_id for row in historical}
    coverage = Counter()
    cohort = {}
    same_destination = {}
    for record in historical:
        message = normalized(record.state.customer_message)
        cohort.setdefault(message, set()).add(record.split)
        if record.response.destination_id in target_ids:
            same_destination.setdefault(record.response.destination_id, []).append((message, record.split))
    scope_values = {field: {normalized(value) for row in catalog.values()
                            if (value := getattr(row, field))} for field in ("product", "region")}
    for record in examples:
        destination = catalog.get(record.response.destination_id)
        if (record.update_intent != intent or not destination or not destination.active_status
                or destination.destination_id not in target_ids or record.response != Target.from_destination(destination)):
            raise ValueError("Example label, taxonomy or update intent does not match the selected destinations.")
        if any(choice.id not in catalog for choice in record.questions[0].choices):
            raise ValueError("Every choice must reference the destination catalog.")
        for field in ("product", "region"):
            supplied, expected = getattr(record.state, field), getattr(destination, field)
            if expected:
                inferred = {scope for scope in scope_values[field]
                            if f" {scope} " in f" {normalized(record.state.customer_message)} "}
                actual = normalized(supplied) if supplied else next(iter(inferred)) if len(inferred) == 1 else None
                if actual != normalized(expected):
                    raise ValueError(f"Example needs unambiguous {field} matching its destination.")
        key = example_key(record)
        message_key = normalized(record.state.customer_message)
        if key in keys or record.ticket_id in ids:
            raise ValueError(f"Duplicate example or ticket ID {record.ticket_id}.")
        previous_splits = cohort.setdefault(message_key, set())
        if previous_splits - {record.split}:
            raise ValueError("Repeated wording must stay in one split across contexts.")
        previous_splits.add(record.split)
        peers = same_destination.setdefault(destination.destination_id, [])
        if any(split != record.split and SequenceMatcher(None, message_key, earlier).ratio() >= .94
               for earlier, split in peers):
            raise ValueError("Near-duplicate tickets for one destination must stay in the same split.")
        peers.append((message_key, record.split))
        keys.add(key)
        ids.add(record.ticket_id)
        coverage[(destination.destination_id, record.split)] += 1
    if any(not coverage[(key, split)] for key in target_ids for split in SPLITS):
        raise ValueError("Supply distinct train, validation and test examples for each selected destination.")
    summary = dict(intent=str(intent), new_examples=len(examples), existing_classes=sorted(target_ids & old_destinations),
                   new_classes=sorted(target_ids - old_destinations), previous_destinations=len(old_destinations),
                   updated_destinations=len(catalog), expands_head=bool(new_destinations), parent=parent.name)
    return catalog, historical, summary


def publish_update(parent, intent, target_ids, new_destinations, examples):
    folder = parent.parent
    with FileLock(folder / ".publish.lock", timeout=30):
        catalog, historical, summary = plan_update(parent, intent, target_ids, new_destinations, examples)
        paths = version_paths(folder)
        if new_destinations:
            largest_registry = max((load_json(path / "labels.json") for path in paths), key=len)
            _, parent_registry, _ = load_snapshot(parent)
            if parent_registry != largest_registry:
                raise ValueError("Add labels from the latest registered taxonomy. Activate its checkpoint first.")
        number = int(paths[-1].name[1:]) + 1
        path = folder / f"v{number:03d}"
        updated = [row.model_copy(update={
            "dataset_version": path.name,
            "questions": (row.questions[0].model_copy(update={"catalog_version": path.name}),),
        }) for row in examples]
        return _publish(path, catalog, [*historical, *updated], summary)
