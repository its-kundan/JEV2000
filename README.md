# Customer Support Routing

An e-commerce support desk needs to send each incoming ticket to the right team across roughly 2,000 queues. Delays, inconsistent assignments and handoffs are expensive. The POC takes a message and, when available, its product and region. It returns a structured category, subcategory, destination and team, or a decision to send the ticket for human review.

## How routing works

```text
Message + optional product and region
  → DistilBERT tokenizer and one local checkpoint
  → destination logits
  → product/region eligibility, temperature scaling, softmax and argmax
  → confidence and context checks
  → Pydantic routing response
```

The flat head produces one score per stable destination ID. The catalog supplies the category, subcategory and team for that ID. Training can add an auxiliary subcategory loss by aggregating logits from the same flat head. This shares supervision across product/region variants without adding a second model or another checkpoint. Confirmed product and region constrain the eligible logits in the default configuration. Missing context still allows suggestions, and the policy can withhold assignment if a scope cannot be confirmed. A review response contains a reason and leaves the assignment fields empty. The engineer view retains the model's suggestions.

The design follows the state-to-typed-decision concept in [TypeSafe's introduction to System One models and Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev). TypeSafe Jev uses a proprietary architecture, parallel sampler and RLCD training. This implementation uses local DistilBERT, supervised cross-entropy, and Python for selection and response validation. The former Jev simulator duplicated a mathematical operation and has been removed from the project.

## Run locally

Python 3.11 or 3.12 is suitable. The refactor was exercised with Python 3.12 on macOS CPU. PyTorch can select CUDA, Apple Silicon MPS or CPU according to availability. The initial standard model download requires network access. Subsequent routing uses local files without paid APIs.

macOS

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generate and train if the workspace has no local learning artifacts

```sh
python -m data.generate_tickets
python -m src.train_decision --config '{"epochs":35,"batch_size":64,"lr":0.001,"max_length":64,"patience":8}'
python -m streamlit run app.py
```

For Windows shells that alter inline JSON quoting, open **Fine-Tuning Lab** and configure the same settings there. Existing checkout users can launch Streamlit directly. In **Model Versions**, inspect a candidate and explicitly activate it. In the measured workspace, `v002` is the best starting checkpoint for the original taxonomy. Versions and datasets use independent counters.

The measured initial runs warm-started from the existing department-trained DistilBERT supplied in the working copy. Reproduce that source with `python -m src.train_distilbert` if needed. With the department checkpoint available, reproduce the context-constrained initial run using

```sh
python -m src.train_decision --source artifacts/support_router/models/distilbert --config '{"epochs":35,"batch_size":64,"lr":0.001,"max_length":64,"patience":8}'
python -m src.learning_evaluation --version v002 > evaluation-v002.json
python -m pytest -q
```

Use the candidate version printed by the training command for evaluation. Set `--device cpu`, `--device mps`, or `--device cuda` to request a particular device. The original unconstrained experiment can be reproduced with `context_constraint: false` inside the JSON configuration, learning rate `0.002`, and patience `6`. Local reports, datasets and model weights live under the Git-ignored `artifacts/learning/` directory. Set `SUPPORT_ROUTER_STORE` to use an independent store.

## Datasets and learning workflow

The canonical JSONL format stores a ticket, state, typed routing question, selected choice, catalog reference, response, source, synthetic flag, annotation, update intent, split and the version that introduced the example. Choices can list a small subset of catalog IDs. Each record must select exactly one ID.

```json
{
  "ticket_id": "DEMO-101",
  "state": {"customer_message": "Checkout declined my card.", "product": "Atlas Cloud", "region": "APAC"},
  "questions": [{
    "question_id": "routing_destination",
    "answer_type": "single_choice",
    "catalog_version": "v001",
    "choices": [{"id": "BILLING-PAYMENT-FAILURE-APAC-001", "selected": true}]
  }],
  "response": {
    "category": "Billing", "subcategory": "Payment failure",
    "destination_id": "BILLING-PAYMENT-FAILURE-APAC-001"
  },
  "source": "Handwritten demo",
  "synthetic": true,
  "annotation": "Single payment failure with confirmed scope",
  "dataset_version": "v001",
  "update_intent": "Initial import",
  "split": "train"
}
```

CSV accepts `customer_message,destination_id,source,synthetic,annotation,split` and optional `ticket_id,product,region`. The wizard stamps the selected intent and published version. The tokenizer converts the state into tensors, and the registry converts the selected destination to an integer index for supervised training.

Use **Model Learning & Data Updates** to select one of five intents.

| Intent | Effect |
| --- | --- |
| Add examples to an existing category | Choose an existing subcategory and queue within the category. Keep the output indices. |
| Add examples to an existing subcategory | Add independently worded examples to its existing queues. Keep the output indices. |
| Introduce a new category | Define category, subcategories, scope and teams. Append new destination indices. |
| Introduce a new subcategory | Extend an existing category with one new issue and its queues. Append indices. |
| Introduce a new routing destination | Add a distinguishable product/region scope under an existing issue. Append its index. |

Each target needs independently worded train, validation and test examples. The wizard enforces catalog consistency, unique ticket IDs, normalization-based duplicate checks and a same-destination near-duplicate check across splits. Annotators should keep related paraphrases together and send fundamentally ambiguous or multi-intent tickets for review. The initial generator assigns entire template families to a split. That policy reduces template leakage and does not establish independence across underlying issue descriptions.

A support engineer can override the suggestion and record why. The administrator can approve the pending feedback for later inclusion in a dataset. The approval itself performs no training. Streamlit navigation is a demonstration feature and provides no access control.

## Checkpoints and evaluation

The update job runs as a local subprocess with a cross-platform training lock. AdamW performs gradient updates from the selected parent checkpoint. Existing-label updates keep the classifier. When labels grow, the trainer copies the old classifier weights and biases into their original rows and initializes only the added rows. Historical replay samples destinations round by round. The wizard exposes learning rate, epochs, batch size, replay ratio, new-example weight, sequence length, frozen layers and early stopping. With the entire encoder frozen, the trainer caches encoder features and updates the head. With fewer frozen layers, gradients also update the unfrozen encoder blocks.

Dataset snapshots contain the catalog, label registry, canonical splits and update manifest. Model snapshots contain tokenizer, checkpoint, registry, catalog, dataset digest, training configuration, metrics, timestamp and lineage. Activation checks checkpoint and snapshot compatibility. It changes a local pointer atomically. Activating a previous model rolls back to its own catalog. A taxonomy expansion starts from the latest registered label set so two snapshots cannot allocate the same output index to different labels.

Evaluation compares parent and candidate on identical examples. It reports category, subcategory and destination accuracy, macro F1, top-K accuracy, per-class scores, latency, review rate and accuracy among assigned tickets. Update cohorts are held out separately. Unsupported parent labels appear as misses and are excluded from its calibration calculations. Model Evaluation shows category confusion and filtered destination errors. Confidence & Anomaly Analysis shows reliability, expected calibration error, coverage and selective accuracy. Temperature scaling uses validation data. High confidence alone cannot reliably identify unfamiliar or multi-intent requests.

## Local experimental results

The original catalog has 2,000 configured output labels. The initial training split contains 6,818 labeled examples across 1,948 destinations, and the test split contains 1,664 tickets across 1,664 destinations. Fifty-two destinations lack training examples, 336 lack test examples, and 207 have fewer than three training examples. The import set aside 1,807 multi-intent or unclear tickets. Each measured checkpoint can emit every class in its registry. Coverage is distinct from demonstrated predictive ability.

| Checkpoint | Test cases | Category accuracy | Subcategory accuracy | Destination accuracy | Macro F1 | Top-5 | Review rate | Auto-routed accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v001` unconstrained flat head | 1,664 | 82.93% | 32.03% | 0.96% | 0.002 | 3.37% | 100.00% | — |
| `v002` context-constrained head | 1,664 | 80.83% | 43.21% | 43.21% | 0.357 | 84.31% | 80.77% | 60.63% |

The `v002` checkpoint trained on CPU in 44.8 seconds, including feature encoding. Held-out median and P95 model scoring latency were 6.61 ms and 7.19 ms at batch size 1, excluding model loading. These timings describe the local run and machine.

The offline TF-IDF baseline reached 62.80% category accuracy on the same test messages. It predicts departments and has no destination head.

| Update candidate | Existing cohort, parent → candidate | Update cohort, parent → candidate | What happened at 0.70 |
| --- | --- | --- | --- |
| `v005` · Duplicate Payment, 2,001 outputs | 43.21% → 40.44% (1,664) | Unsupported → 2/3 ranked first | All three sent to review |
| `v006` · Loyalty & Rewards, 2,004 outputs | 40.49% → 42.59% (1,667) | Unsupported → 0/3 first and 2/3 in top five | All three sent to review |
| `v007` · Existing Billing payment failure, 2,000 outputs | 43.21% → 44.23% (1,664) | 0/1 → 0/1 ranked first | The update example went to review |
| `v008` · UPI Payment Reversal, 2,005 outputs | 42.51% → 38.20% (1,670) | Unsupported → 1/1 ranked first | The update example went to review |

Existing-cohort values are exact destination accuracy. The first Duplicate Payment run (`v003`) also ranked two of three update tickets first and dropped to 30.83% on the existing cohort. A stronger replay configuration reduced the regression in the repeat run. These update cohorts are exploratory and too small to establish reliable adaptation. The requested exact duplicate-charge demo message still went to human review.

## Alternatives and limitations

| Approach | Trade-off |
| --- | --- |
| Keyword rules | Simple to explain and inspect. Rules accumulate quickly as product language and categories change. |
| TF-IDF and logistic regression | Low-cost offline comparison. Vocabulary overlap can limit generalization to paraphrases. The legacy benchmark remains available through `python -m src.baseline_model`. |
| Generative LLM with structured output | Flexible when options change frequently. Adds generation latency and possible API cost, and needs schema and taxonomy validation. |
| Single System One-inspired DistilBERT | One learned pass, fixed choices, typed results and controlled adaptation. Requires a managed registry and enough examples for each new label. |

The seed catalog preserves the original IDs and eight categories. It has five Billing subcategories, below the requested 10–12. New issues can be added through the wizard without displacing the existing destinations. The fixed initial catalog ties many teams to synthetic products and regions, so unscoped messages can go to review. The English checkpoint has no multilingual evaluation. Synthetic benchmarks do not establish performance on historical customer tickets. Confidence and historical replay do not eliminate routing errors or forgetting.

[Manager presentation and runbook](MANAGER_DEMO.md)
