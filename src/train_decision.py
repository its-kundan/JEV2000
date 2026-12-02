"""Train and evaluate a candidate DistilBERT leaf classifier."""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from filelock import FileLock, Timeout
from pydantic import Field
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.common import MODEL, setup_torch, write_json
from src.confidence_calibration import fit_temperature
from src.decision_model import DecisionModel, QueueScopes, expand_classifier, model_snapshot
from src.decision_schema import Contract
from src.learning_data import (STORE, initialize, load_examples, load_snapshot, snapshot_digest,
                               timestamp, version_paths)
from src.learning_evaluation import evaluate
from src.router_config import CONFIG


class TrainingConfig(Contract):
    epochs: int = Field(ge=1, le=100, default=3)
    lr: float = Field(gt=0, le=1, default=3e-4)
    batch_size: int = Field(ge=1, le=256, default=32)
    replay_ratio: float = Field(ge=0, le=1000, default=20)
    max_length: int = Field(ge=16, le=512, default=96)
    freeze_layers: int = Field(ge=0, le=6, default=6)
    patience: int = Field(ge=0, le=100, default=2)
    seed: int = 42
    context_constraint: bool = True
    new_example_weight: float = Field(ge=1, le=100, default=8)


def historical_replay(records, limit, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for record in records:
        groups[record.response.destination_id].append(record)
    keys = sorted(groups)
    rng.shuffle(keys)
    for group in groups.values():
        rng.shuffle(group)
    sample = []
    while keys and len(sample) < limit:
        remaining = []
        for key in keys:
            sample.append(groups[key].pop())
            if len(sample) == limit:
                break
            if groups[key]:
                remaining.append(key)
        keys = remaining
    return sample


def loader(rows, tokenizer, labels, cfg, scopes, shuffle=False, update_version=None):
    def collate(records):
        batch = tokenizer([row.state.model_text() for row in records], padding=True, truncation=True,
                          max_length=cfg.max_length, return_tensors="pt")
        gold = torch.tensor([labels[row.response.destination_id] for row in records])
        mask = torch.tensor([scopes.mask(row.state) for row in records]) if scopes else torch.ones(
            (len(records), len(labels)), dtype=torch.bool)
        if not mask.gather(1, gold[:, None]).all():
            raise ValueError("An example's product or region is incompatible with its destination.")
        weights = torch.tensor([cfg.new_example_weight if row.dataset_version == update_version else 1.
                                for row in records])
        return batch, gold, mask, weights
    return DataLoader(rows, batch_size=cfg.batch_size, collate_fn=collate, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(cfg.seed))


def cache_encoder(model, batches, device, cfg, shuffle):
    model.eval()
    states, labels, masks, weights = [], [], [], []
    with torch.no_grad():
        for batch, gold, mask, weight in batches:
            states.append(model.distilbert(**batch.to(device)).last_hidden_state[:, 0].cpu())
            labels.append(gold)
            masks.append(mask)
            weights.append(weight)
    return DataLoader(TensorDataset(torch.cat(states), torch.cat(labels), torch.cat(masks), torch.cat(weights)), batch_size=cfg.batch_size,
                      shuffle=shuffle, generator=torch.Generator().manual_seed(cfg.seed))


def forward(model, inputs, device, frozen):
    if frozen:
        hidden = model.pre_classifier(inputs.to(device)).relu()
        return model.classifier(model.dropout(hidden))
    return model(**inputs.to(device)).logits


def train(store, dataset, config, device="auto", parent=None, source=MODEL, max_steps=None, eval_limit=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = setup_torch(device, config.seed)
    catalog, labels, dataset_run = load_snapshot(dataset)
    manifest = None
    folders = store / "models"
    folders.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".candidate-", dir=folders) as temp:
        stage = Path(temp)
        train_rows, val_rows, test_rows = (load_examples(dataset, split)
                                          for split in ("train", "validation", "test"))
        parent_path = folders / parent if parent else None
        previous = None
        if parent_path:
            _, previous, manifest = model_snapshot(parent_path)
            if dataset_run["parent"] != manifest["dataset_version"] or manifest.get("smoke"):
                raise ValueError("Update dataset must descend directly from the parent model's dataset.")
            source = str(parent_path)
            new = [row for row in train_rows if row.dataset_version == dataset.name]
            old = [row for row in train_rows if row.dataset_version != dataset.name]
            train_rows = new + historical_replay(old, round(len(new) * config.replay_ratio), config.seed)
        elif dataset_run["parent"] is not None:
            raise ValueError("An update dataset needs a parent model.")
        if not train_rows or not val_rows or not test_rows:
            raise ValueError("Training, validation and test splits must all contain labeled examples.")
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source, attn_implementation="eager")
        expand_classifier(model, labels, previous)
        model.to(device)
        layers = model.distilbert.transformer.layer
        if config.freeze_layers > len(layers):
            raise ValueError("Frozen layer count exceeds the encoder depth.")
        if config.freeze_layers:
            model.distilbert.embeddings.requires_grad_(False)
            for layer in layers[:config.freeze_layers]:
                layer.requires_grad_(False)
        frozen = config.freeze_layers == len(layers)
        if parent and frozen:
            model.pre_classifier.requires_grad_(False)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=config.lr)
        criterion = torch.nn.CrossEntropyLoss(reduction="none")
        scopes = QueueScopes(catalog) if config.context_constraint else None
        training = loader(train_rows, tokenizer, labels, config, scopes, shuffle=not frozen,
                          update_version=dataset.name if parent else None)
        validation = loader(val_rows, tokenizer, labels, config, scopes)
        groups = defaultdict(list)
        for key, index in labels.items():
            groups[catalog[key].subcategory_id].append(index)
        target_groups = torch.empty(len(labels), dtype=torch.long)
        group_indices = torch.full((len(groups), max(map(len, groups.values()))), len(labels), dtype=torch.long)
        for index, group in enumerate(groups.values()):
            group_indices[index, :len(group)] = torch.tensor(group)
            target_groups[group] = index
        group_indices, target_groups = group_indices.to(device), target_groups.to(device)
        started = time.perf_counter()
        if frozen:
            print("Encoding training and validation examples with the frozen encoder.", flush=True)
            if max_steps:
                training = loader(train_rows[:max_steps * config.batch_size], tokenizer, labels, config, scopes,
                                  update_version=dataset.name if parent else None)
            training = cache_encoder(model, training, device, config, True)
            validation = cache_encoder(model, validation, device, config, False)
        print(f"Fitting {len(labels)} outputs on {len(train_rows)} eligible training records using {device}.", flush=True)
        best, best_epoch, history, steps = -1, 0, [], 0
        for epoch in range(1, config.epochs + 1):
            model.train()
            total_loss, count = 0., 0
            for inputs, gold, mask, weights in training:
                optimizer.zero_grad(set_to_none=True)
                gold = gold.to(device)
                logits = forward(model, inputs, device, frozen)
                loss = criterion(logits.masked_fill(~mask.to(device), -1e4), gold)
                if scopes:
                    padded = torch.nn.functional.pad(logits, (0, 1), value=-1e4)
                    grouped = padded[:, group_indices].logsumexp(dim=-1)
                    loss = loss + 0.5 * criterion(grouped, target_groups[gold])
                loss = (loss * weights.to(device)).sum() / weights.sum().to(device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                optimizer.step()
                total_loss += loss.item() * len(gold)
                count += len(gold)
                steps += 1
                if max_steps and steps >= max_steps:
                    break
            model.eval()
            with torch.inference_mode():
                outputs, targets, losses = [], [], []
                for inputs, gold, mask, _ in validation:
                    logits = forward(model, inputs, device, frozen).masked_fill(~mask.to(device), -1e4)
                    losses.append(criterion(logits, gold.to(device)).sum().item())
                    outputs.append(logits.cpu().numpy())
                    targets.extend(gold.tolist())
            logits = np.concatenate(outputs)
            predictions = logits.argmax(axis=1)
            gold_labels = np.asarray(targets)
            score = f1_score(gold_labels, predictions, average="macro", zero_division=0)
            validation_cohorts = {}
            selection_score = score
            if parent:
                update_mask = np.asarray([row.dataset_version == dataset.name for row in val_rows])
                for name, idx in (("existing", ~update_mask), ("update", update_mask)):
                    validation_cohorts[f"validation_{name}_macro_f1"] = f1_score(
                        gold_labels[idx], predictions[idx], average="macro", zero_division=0)
                selection_score = sum(validation_cohorts.values()) / len(validation_cohorts)
            row = dict(epoch=epoch, training_loss=total_loss / count, validation_loss=sum(losses) / len(targets),
                       validation_macro_f1=score, optimizer_steps=steps,
                       selection_score=selection_score, **validation_cohorts)
            history.append(row)
            print(json.dumps(row), flush=True)
            if selection_score > best:
                best, best_epoch = selection_score, epoch
                temperature = fit_temperature(logits, np.asarray(targets))
                model.save_pretrained(stage, safe_serialization=True)
                tokenizer.save_pretrained(stage)
            if (max_steps and steps >= max_steps) or (config.patience and epoch - best_epoch >= config.patience):
                break
        run = dict(context_constraint=config.context_constraint, dataset_version=dataset.name, catalog_version=dataset.name, dataset_digest=snapshot_digest(dataset),
                   parent_model=parent, update_intent=dataset_run["intent"], created_at=timestamp(),
                   source=source, config=config.model_dump(), trainable_parameters=sum(p.numel() for p in parameters),
                   frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                   head_size=len(labels), temperature=temperature, history=history, best_epoch=best_epoch,
                   training_seconds=time.perf_counter() - started, training_records=len(train_rows),
                   replay_records=len(train_rows) - len(new) if parent else 0,
                   device=str(device), smoke=bool(max_steps or eval_limit))
        write_json(stage / "run.json", run)
        write_json(stage / "labels.json", labels)
        write_json(stage / "catalog.json", [row.model_dump(mode="json") for row in catalog.values()])
        del model, optimizer, parameters
        candidate = DecisionModel(stage, device)
        original_tests = [row for row in test_rows if row.dataset_version != dataset.name] if parent else test_rows
        new_tests = [row for row in test_rows if row.dataset_version == dataset.name] if parent else []
        if eval_limit:
            original_tests, new_tests = original_tests[:eval_limit], new_tests[:eval_limit]
        threshold, top_k = CONFIG["confidence_threshold"], CONFIG["top_k"]
        print("Evaluating held-out examples and confidence.", flush=True)
        scored = dict(old=evaluate(candidate, original_tests, catalog, threshold, top_k),
                      update=evaluate(candidate, new_tests, catalog, threshold, top_k))
        del candidate
        if parent:
            baseline = DecisionModel(parent_path, device)
            scored["parent_old"] = evaluate(baseline, original_tests, catalog, threshold, top_k)
            scored["parent_update"] = evaluate(baseline, new_tests, catalog, threshold, top_k)
        scored["overall"] = combine_evaluations(scored["old"], scored["update"])
        run["evaluation"] = scored
        write_json(stage / "run.json", run)
        existing = version_paths(folders)
        number = int(existing[-1].name[1:]) + 1 if existing else 1
        destination = folders / f"v{number:03d}"
        stage.rename(destination)
        print(f"Published candidate {destination.name}", flush=True)
        return destination


def combine_evaluations(old, new):
    if not new:
        return {key: old[key] for key in ("examples", "destination_accuracy", "category_accuracy",
                                          "subcategory_accuracy", "top_k_accuracy", "review_rate")}
    total = old["examples"] + new["examples"]
    return {"examples": total, **{key: (old[key] * old["examples"] + new[key] * new["examples"]) / total
                                  for key in ("destination_accuracy", "category_accuracy",
                                              "subcategory_accuracy", "top_k_accuracy", "review_rate")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--dataset", default="v001")
    parser.add_argument("--parent")
    parser.add_argument("--source", default=MODEL)
    parser.add_argument("--config", default="{}")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-limit", type=int)
    args = parser.parse_args()
    if any(value is not None and value <= 0 for value in (args.max_steps, args.eval_limit)):
        parser.error("Smoke limits must be positive.")
    args.store.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(args.store / ".training.lock", timeout=0):
            initialize(args.store)
            train(args.store, args.store / "datasets" / args.dataset, TrainingConfig.model_validate_json(args.config),
                  args.device, args.parent, args.source, args.max_steps, args.eval_limit)
    except Timeout:
        parser.exit(1, "Another training job holds the local training lock.\n")


if __name__ == "__main__":
    main()
