from collections import Counter

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import load_file
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

from src.decision_model import (DecisionModel, QueueScopes, activate, active_version, decision_from_logits,
                                expand_classifier, model_snapshot)
from src.decision_schema import Destination, Intent, RoutingResponse, TicketState
from src.learning_data import (_publish, catalog_index, import_examples, initial_catalog, load_examples, load_snapshot,
                               make_example, publish_update)
from src.learning_feedback import Feedback, read_feedback, review_feedback, submit_feedback
from src.train_decision import TrainingConfig, historical_replay, train


def queue(key, category="Billing", subcategory="Payment failure", **kwargs):
    return Destination(destination_id=key, category_id=category.upper(), category_name=category,
                       category_description=f"{category} requests.", subcategory_id=subcategory.replace(" ", "-"),
                       subcategory_name=subcategory, team_name=f"{key} Operations", description=f"Handles {subcategory}.",
                       **kwargs)


def records(target, intent, texts):
    return [make_example(dict(customer_message=text, source="Test fixtures", synthetic=True,
                              annotation="One verified issue", split=split), target, "draft", intent)
            for split, text in zip(("train", "validation", "test"), texts)]


@pytest.fixture
def dataset(tmp_path):
    billing = queue("CHECKOUT")
    refund = queue("REFUND", "Refunds", "Refund request")
    rows = records(billing, "Initial import", ["Card rejected each time", "Check failed checkout", "Cannot settle invoice"])
    rows += records(refund, "Initial import", ["I need money back", "Credit me for my return", "Reimburse the purchase"])
    rows = [row.model_copy(update={"dataset_version": "v001"}) for row in rows]
    return _publish(tmp_path / "datasets" / "v001", catalog_index([billing, refund]), rows,
                    dict(intent="Initial import", parent=None))


def test_initial_catalog_size_and_unique_ids():
    catalog = catalog_index(initial_catalog())
    assert len(catalog) == 2000
    assert len(set(catalog)) == 2000
    assert len({row.category_id for row in catalog.values()}) == 8
    assert all(row.region and row.product for row in catalog.values())


@pytest.mark.parametrize("intent", list(Intent))
def test_update_intents_and_label_order(dataset, intent):
    catalog, previous, _ = load_snapshot(dataset)
    if intent == Intent.CATEGORY:
        target = queue("POINTS", "Loyalty", "Missed points")
    elif intent == Intent.SUBCATEGORY:
        target = queue("WIRE", subcategory="Wire reversal")
    elif intent == Intent.DESTINATION:
        target = queue("ENTERPRISE", product="Enterprise")
    else:
        target = catalog["CHECKOUT"]
    rows = records(target, intent, ["Payment error after using the new portal", "Could you check this bad card response?",
                                   "Bank statement disagrees with what I saw on screen"])
    if target.product:
        rows = [row.model_copy(update={"state": row.state.model_copy(update={"product": target.product})})
                for row in rows]
    additions = [target] if target.destination_id not in previous else []
    result = publish_update(dataset, intent, [target.destination_id], additions, rows)
    _, updated, manifest = load_snapshot(result)
    assert all(updated[key] == index for key, index in previous.items())
    assert len(updated) == len(previous) + len(additions)
    assert manifest["expands_head"] is bool(additions)
    assert manifest["new_examples"] == 3
    assert load_examples(result, "test")[-1].dataset_version == "v002"
    assert load_examples(result, "test")[-1].questions[0].catalog_version == "v002"
    if additions:
        assert updated[target.destination_id] == len(previous)


def test_duplicate_choice_and_split_validation(dataset):
    catalog, _, _ = load_snapshot(dataset)
    intent = Intent.CATEGORY_EXAMPLES
    rows = records(catalog["CHECKOUT"], intent, ["Card rejected each time", "another validation", "another test"])
    with pytest.raises(ValueError, match="Duplicate"):
        publish_update(dataset, intent, ["CHECKOUT"], [], rows)
    rows = records(catalog["CHECKOUT"], intent, ["Payment refused by European provider number 23",
                                                  "Payment refused by European provider number 26", "distinct holdout"])
    with pytest.raises(ValueError, match="Near-duplicate"):
        publish_update(dataset, intent, ["CHECKOUT"], [], rows)
    broken = rows[0].model_dump(mode="json")
    broken["questions"][0]["choices"][0]["selected"] = False
    with pytest.raises(ValidationError, match="exactly one"):
        from src.decision_schema import Example
        Example.model_validate(broken)


def test_imports(dataset):
    catalog, _, _ = load_snapshot(dataset)
    intent = Intent.SUBCATEGORY_EXAMPLES
    csv = ("customer_message,destination_id,source,synthetic,annotation,split\n"
           "Card failed,CHECKOUT,Fixture,true,One intent,train\n")
    imported = import_examples(csv, ".csv", catalog, "v002", intent)
    assert imported[0].response.destination_id == "CHECKOUT"
    assert import_examples(imported[0].model_dump_json(), ".jsonl", catalog, "v002", intent) == imported


def test_expansion_preserves_weights():
    labels = {"CHECKOUT": 0, "REFUND": 1}
    model = DistilBertForSequenceClassification(DistilBertConfig(dim=12, n_layers=1, n_heads=2, hidden_dim=16,
                                                                vocab_size=10))
    expand_classifier(model, labels)
    weights, bias = model.classifier.weight.detach().clone(), model.classifier.bias.detach().clone()
    head = model.classifier
    expand_classifier(model, labels, labels)
    assert model.classifier is head
    expand_classifier(model, {**labels, "POINTS": 2}, labels)
    torch.testing.assert_close(model.classifier.weight[:2], weights, rtol=0, atol=0)
    torch.testing.assert_close(model.classifier.bias[:2], bias, rtol=0, atol=0)
    assert model.config.id2label[2] == "POINTS"
    with pytest.raises(ValueError, match="preserved"):
        expand_classifier(model, {"CHECKOUT": 1, "REFUND": 0, "POINTS": 2}, model.config.label2id)


def test_replay_is_balanced_and_repeatable(dataset):
    examples = load_examples(dataset, "train")
    many = [examples[0]] * 8 + [examples[1]] * 5
    sample = historical_replay(many, 6, 42)
    assert sample == historical_replay(many, 6, 42)
    assert Counter(row.response.destination_id for row in sample) == {"CHECKOUT": 3, "REFUND": 3}


def test_deterministic_route_validates_context_and_threshold():
    targets = catalog_index([queue("PAY-WEST", region="West"), queue("PAY-EAST", region="East")])
    message = TicketState(customer_message="My card failed.", region="East")
    scope = QueueScopes(targets)
    assert scope.mask(message) == [False, True]
    result, alternatives = decision_from_logits([5, 2], message, targets, tuple(targets), "v001", .7, 5,
                                                  mask=scope.mask(message))
    assert result.destination_id == alternatives[0][0] == "PAY-EAST"
    assert result.confidence == 1
    with pytest.raises(ValidationError):
        RoutingResponse.model_validate({**result.model_dump(), "category": "Wrong"}, context={"catalog": targets})
    low, ranked = decision_from_logits([2, 2.2], message, targets, tuple(targets), "v001", .9, 5)
    assert low.requires_human_review and low.destination_id is None
    assert ranked[0][0] == "PAY-EAST"
    missing, _ = decision_from_logits([5, 0], TicketState(customer_message="Card failed"), targets,
                                      tuple(targets), "v001", .7, 5)
    assert missing.requires_human_review
    for value in ("", "  ", None, 1):
        with pytest.raises(ValidationError):
            TicketState(customer_message=value)


def test_feedback_can_only_be_approved_once(tmp_path):
    feedback = Feedback(ticket_id="TICKET-1", state=dict(customer_message="Please refund me"),
                        original_destination="CHECKOUT", destination_id="REFUND", reason="Confirmed request",
                        model_version="v001")
    submit_feedback(tmp_path, feedback)
    row = read_feedback(tmp_path)[0]
    assert row["status"] == "pending"
    review_feedback(tmp_path, row["feedback_id"], "approved")
    assert read_feedback(tmp_path)[0]["status"] == "approved"
    with pytest.raises(ValueError):
        submit_feedback(tmp_path, feedback)


def test_real_training_save_load_activation_rollback_and_update(dataset, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    vocab = base / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nplease\ncard\nmy\npayment\ncheck\n")
    DistilBertTokenizerFast(vocab_file=str(vocab)).save_pretrained(base)
    config = DistilBertConfig(vocab_size=10, n_layers=1, dim=16, hidden_dim=32, n_heads=2,
                             max_position_embeddings=32)
    DistilBertForSequenceClassification(config).save_pretrained(base)
    settings = TrainingConfig(epochs=1, max_length=24, freeze_layers=0, lr=.003)
    smoke = train(tmp_path, dataset, settings, "cpu", source=str(base), max_steps=1)
    actual = load_file(smoke / "model.safetensors")
    original = load_file(base / "model.safetensors")
    key = "distilbert.embeddings.word_embeddings.weight"
    assert not torch.equal(actual[key], original[key])
    assert model_snapshot(smoke)[2]["history"][0]["optimizer_steps"] == 1
    with pytest.raises(ValueError, match="Smoke"):
        activate(tmp_path, smoke.name)
    parent = train(tmp_path, dataset, settings, "cpu", source=str(base))
    assert active_version(tmp_path) is None
    activate(tmp_path, parent.name)
    assert active_version(tmp_path) == parent.name
    target = queue("POINTS", "Loyalty", "Missed points")
    intent = Intent.CATEGORY
    update = publish_update(dataset, intent, ["POINTS"], [target],
                            records(target, intent, ["Missing my reward", "Points never added", "I did not earn credit"]))
    with pytest.raises(ValueError, match="descend directly"):
        train(tmp_path, dataset, settings, "cpu", parent=parent.name)
    candidate = train(tmp_path, update, settings, "cpu", parent=parent.name)
    assert active_version(tmp_path) == parent.name
    assert model_snapshot(candidate)[2]["evaluation"]["parent_update"]["unsupported_gold_examples"] == 1
    activate(tmp_path, candidate.name)
    router = DecisionModel(candidate)
    result, alternatives = router.route("Please check my card.", threshold=0)
    assert result.destination_id == alternatives[0][0]
    assert result.inference_latency_ms > 0
    assert np.isclose(sum(score for _, score in alternatives), 1)
    activate(tmp_path, parent.name)
    assert active_version(tmp_path) == parent.name
    (update / "test.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="incompatible"):
        activate(tmp_path, candidate.name)
    assert active_version(tmp_path) == parent.name
