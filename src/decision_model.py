"""Versioned DistilBERT checkpoint loading and deterministic ticket decisions."""

import time
from uuid import uuid4

import numpy as np
import torch
from filelock import FileLock
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.common import load_json, write_json
from src.confidence_calibration import probabilities
from src.decision_schema import RoutingResponse, TicketState
from src.learning_data import STORE, load_snapshot, normalized, snapshot_digest


def expand_classifier(model, labels, previous=None):
    if previous is not None:
        expected = {key: i for i, key in enumerate(previous)}
        if previous != expected or model.config.label2id != previous:
            raise ValueError("Parent checkpoint and label registry disagree.")
        if any(labels.get(key) != index for key, index in previous.items()):
            raise ValueError("Existing label indices must be preserved.")
    if list(labels.values()) != list(range(len(labels))):
        raise ValueError("Label indices must be contiguous and ordered.")
    old = model.classifier
    if previous != labels:
        new = torch.nn.Linear(old.in_features, len(labels), device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.normal_(std=model.config.initializer_range)
            new.bias.zero_()
            if previous:
                new.weight[:len(previous)].copy_(old.weight)
                new.bias[:len(previous)].copy_(old.bias)
        model.classifier = new
    model.num_labels = model.config.num_labels = len(labels)
    model.config.id2label = {index: key for key, index in labels.items()}
    model.config.label2id = labels.copy()


def active_version(store=STORE):
    pointer = store / "active.json"
    return load_json(pointer)["version"] if pointer.exists() else None


def model_snapshot(path):
    manifest = load_json(path / "run.json")
    dataset = path.parent.parent / "datasets" / manifest["dataset_version"]
    catalog, registry, _ = load_snapshot(dataset)
    if (manifest["dataset_digest"] != snapshot_digest(dataset)
            or load_json(path / "labels.json") != registry
            or load_json(path / "catalog.json") != load_json(dataset / "catalog.json")
            or manifest["catalog_version"] != dataset.name):
        raise ValueError("Model, catalog and dataset snapshots are incompatible.")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if (config.model_type != "distilbert" or config.label2id != registry
            or config.id2label != dict(enumerate(registry))):
        raise ValueError("Checkpoint indices do not match the registry.")
    return catalog, registry, manifest


def activate(store, version):
    path = store / "models" / version
    with FileLock(store / ".active.lock", timeout=15):
        _, _, manifest = model_snapshot(path)
        if manifest.get("smoke"):
            raise ValueError("Smoke checkpoints cannot be activated.")
        if not manifest.get("evaluation"):
            raise ValueError("Evaluate the candidate before activation.")
        # Check the serialized weights and tokenizer before changing the pointer.
        DecisionModel(path)
        write_json(store / "active.json", {"version": version})


class QueueScopes:
    """Match explicit or uniquely mentioned catalog context independently of issue prediction."""

    def __init__(self, catalog):
        self.fields = ("product", "region")
        self.values = {field: {normalized(value) for row in catalog.values()
                               if (value := getattr(row, field))} for field in self.fields}
        self.requirements = [tuple(normalized(getattr(row, field) or "") for field in self.fields)
                             for row in catalog.values()]
        self.active = [row.active_status for row in catalog.values()]

    def mask(self, state):
        message = f" {normalized(state.customer_message)} "
        scopes = []
        for field in self.fields:
            supplied = getattr(state, field)
            matches = {value for value in self.values[field] if f" {value} " in message}
            if supplied:
                scopes.append({normalized(supplied)})
            else:
                scopes.append(matches if len(matches) == 1 else set())
        return [active and all(not expected or not allowed or expected in allowed
                               for expected, allowed in zip(requirements, scopes))
                for requirements, active in zip(self.requirements, self.active)]


def matches_context(state, destination):
    message = f" {normalized(state.customer_message)} "
    for field in ("product", "region"):
        expected = getattr(destination, field)
        supplied = getattr(state, field)
        if expected:
            if supplied:
                if normalized(supplied) != normalized(expected):
                    return False
            elif f" {normalized(expected)} " not in message:
                return False
    return True


def review_reason(state, destination, catalog, confidence, threshold):
    if not destination.active_status:
        return "The suggested destination is inactive."
    if destination.subcategory_name == "Unclear request":
        return "Ask the customer for more details."
    if not matches_context(state, destination):
        return "Confirm the product and region before assigning this ticket."
    if any(other.destination_id != destination.destination_id and other.active_status
           and other.subcategory_id == destination.subcategory_id and matches_context(state, other)
           for other in catalog.values()):
        return "The available context matches multiple queues. An engineer should confirm the destination."
    if confidence < threshold:
        return "The routing confidence is below the review threshold."
    return None


def decision_from_logits(logits, state, catalog, labels, version, threshold, elapsed, temperature=1, k=5, mask=None):
    if not 0 <= threshold <= 1 or not 0 < temperature < float("inf") or k < 1:
        raise ValueError("Invalid decision settings.")
    logits = np.asarray(logits)
    if logits.shape != (len(labels),) or not len(labels) or not np.isfinite(logits).all():
        raise ValueError("Invalid classifier scores.")
    scores = scoped_scores(logits, temperature, mask)
    winner = int(np.argmax(scores))
    target = catalog[labels[winner]]
    confidence = float(scores[winner])
    reason = review_reason(state, target, catalog, confidence, threshold)
    assignment = {} if reason else dict(category=target.category_name, subcategory=target.subcategory_name,
                                        destination_id=target.destination_id, assigned_team=target.team_name)
    response = RoutingResponse.model_validate(
        dict(ticket_id=f"TICKET-{uuid4().hex}", confidence=confidence, requires_human_review=bool(reason),
             review_reason=reason, routing_status="human_review" if reason else "recommended", model_version=version,
             inference_latency_ms=elapsed, **assignment), context={"catalog": catalog},
    )
    alternatives = [(labels[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]
    return response, alternatives


def scoped_scores(logits, temperature, mask=None):
    logits = np.asarray(logits)
    if mask is not None and any(mask):
        logits = np.where(mask, logits, -np.inf)
    return probabilities(logits, temperature)


class DecisionModel:
    def __init__(self, path, device="cpu"):
        self.catalog, registry, self.run = model_snapshot(path)
        self.labels = tuple(registry)
        self.version = path.name
        self.device = device
        if str(device) == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, attn_implementation="eager").to(device).eval()
        self.temperature = self.run["temperature"]
        self.scopes = QueueScopes(self.catalog) if self.run.get("context_constraint") else None

    @torch.inference_mode()
    def logits(self, states):
        batch = self.tokenizer([state.model_text() for state in states], padding=True, truncation=True,
                               max_length=self.run["config"]["max_length"], return_tensors="pt")
        return self.model(**batch.to(self.device)).logits.cpu().numpy()

    def route(self, message, *, region=None, product=None, threshold=.7, k=5):
        started = time.perf_counter()
        state = TicketState(customer_message=message, region=region, product=product)
        logits = self.logits([state])[0]
        result, alternatives = decision_from_logits(
            logits, state, self.catalog, self.labels, self.version, threshold,
            0, self.temperature, k, self.scopes.mask(state) if self.scopes else None)
        return result.model_copy(update={"inference_latency_ms": (time.perf_counter() - started) * 1000}), alternatives
