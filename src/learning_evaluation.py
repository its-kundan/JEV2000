"""Held-out routing measurements and confidence analysis."""

from collections import Counter
from time import perf_counter

import numpy as np
from sklearn.metrics import classification_report, f1_score

from src.confidence_calibration import calibration_metrics
from src.decision_model import review_reason, scoped_scores


def evaluate(model, examples, truth_catalog, threshold, k=5):
    if not examples:
        return None
    scores, latency = [], []
    model.logits([examples[0].state])
    for example in examples:
        started = perf_counter()
        logits = model.logits([example.state])[0]
        scopes = model.scopes.mask(example.state) if model.scopes else None
        scores.append(scoped_scores(logits, model.temperature, scopes))
        latency.append((perf_counter() - started) * 1000)
    scores = np.stack(scores)
    ranking = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    predicted = [model.labels[row[0]] for row in ranking]
    gold = [row.response.destination_id for row in examples]
    correct = np.array([left == right for left, right in zip(predicted, gold)])
    confidence = scores.max(axis=1)
    actual, suggested = [truth_catalog[key] for key in gold], [model.catalog[key] for key in predicted]
    reasons = [review_reason(row.state, target, model.catalog, float(score), threshold)
               for row, target, score in zip(examples, suggested, confidence)]
    routed = np.array([reason is None for reason in reasons])
    label_indices = {key: index for index, key in enumerate(model.labels)}
    compatible = np.array([key in label_indices for key in gold])
    calibration = None
    if compatible.any():
        calibration = calibration_metrics(scores[compatible], np.array([label_indices[key] for key in gold
                                                                       if key in label_indices]))
        calibration["examples"] = int(compatible.sum())
    eligible = np.array([review_reason(row.state, target, model.catalog, float(score), 0) is None
                         for row, target, score in zip(examples, suggested, confidence)])
    curve = []
    for cutoff in sorted({*np.linspace(0, 1, 21).tolist(), threshold}):
        accepted = eligible & (confidence >= cutoff)
        curve.append(dict(threshold=cutoff, coverage=float(accepted.mean()),
                          selective_accuracy=float(correct[accepted].mean()) if accepted.any() else None))
    labels = sorted(set(gold) | set(predicted))
    report = classification_report(gold, predicted, labels=labels, output_dict=True, zero_division=0)
    return dict(
        examples=len(examples), unsupported_gold_examples=int((~compatible).sum()),
        category_accuracy=np.mean([a.category_id == b.category_id for a, b in zip(actual, suggested)]).item(),
        subcategory_accuracy=np.mean([a.subcategory_id == b.subcategory_id for a, b in zip(actual, suggested)]).item(),
        destination_accuracy=float(correct.mean()), macro_f1=f1_score(gold, predicted, labels=labels, average="macro"),
        top_k=k, top_k_accuracy=float(np.mean([key in {model.labels[i] for i in row if score[i] > 0}
                                               for key, row, score in zip(gold, ranking, scores)])),
        median_ms=float(np.median(latency)), p95_ms=float(np.percentile(latency, 95)),
        review_rate=float((~routed).mean()),
        routed_accuracy=float(correct[routed].mean()) if routed.any() else None, threshold=threshold,
        calibration=calibration, threshold_curve=curve, per_class={key: report[key] for key in labels},
        decisions=[dict(ticket_id=row.ticket_id, actual=a.destination_id, predicted=b.destination_id,
                        actual_category=a.category_name, predicted_category=b.category_name,
                        actual_subcategory=a.subcategory_name, predicted_subcategory=b.subcategory_name,
                        confidence=float(score), review_reason=reason)
                   for row, a, b, score, reason in zip(examples, actual, suggested, confidence, reasons)],
        confusions=[dict(actual=a, predicted=b, count=count) for (a, b), count in
                    Counter(zip(gold, predicted)).most_common() if a != b],
    )


def main():
    import argparse
    import json
    from pathlib import Path

    from src.decision_model import DecisionModel
    from src.learning_data import STORE, load_examples
    from src.router_config import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--threshold", type=float, default=CONFIG["confidence_threshold"])
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be in [0, 1].")
    model = DecisionModel(args.store / "models" / args.version)
    dataset = args.store / "datasets" / model.run["dataset_version"]
    print(json.dumps(evaluate(model, load_examples(dataset, "test"), model.catalog, args.threshold, CONFIG["top_k"]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
