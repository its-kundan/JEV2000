# Customer support routing demo

## Before the meeting

Start the existing workspace with `python -m streamlit run app.py`. See [README](README.md) for a clean setup. In **Model Versions**, inspect and activate the original context-constrained checkpoint (`v002` in the measured workspace) for the routing example. Training creates candidates separately, so this approval also demonstrates the activation step. Keep the **Model Evaluation** and **Fine-Tuning Lab** pages available in separate tabs. Check the version names against your local artifacts.

The checkpoints below were already trained on CPU. A live wizard run and a live subprocess are separate parts of the demo. Use the saved evaluation screens when the meeting has a strict time limit.

## Presentation script

**0:00–1:00 · The business problem.** “A support desk needs to assign a request to one of about 2,000 queues. The input is a message plus known product and region. The result is a support team and stable destination ID, or a request for human review.”

**1:00–2:30 · Route a ticket.** Open **Customer Support Routing** with `v002` active. Enter “From NA, about Atlas Cloud — I'd like the payment reversed.” The measured run recommended Refunds → Refund request → Atlas Cloud refund team for NA. Use the same message without product and region to demonstrate a review scenario. Then enter “I was charged twice for my order. Please refund the extra amount.” This exact unscoped message went to review in the measured Duplicate Payment update. In **Support Engineer**, inspect the alternatives and show the override and correction reason. Explain that one model produces the scores, Python selects the highest eligible score, and Pydantic validates the routing result.

**2:30–4:00 · Add examples without expanding outputs.** In **Model Learning & Data Updates**, select **Add examples to an existing category**. Choose Billing → Payment failure → Atlas Cloud / APAC. Use a message such as “My UPI transaction failed but the amount was deducted,” and provide verified context and independently worded validation and test examples. Preview the changes. The destination count and old indices stay fixed. Show candidate `v007` for the precomputed update, including the parent and candidate on the same holdout. Both missed the single update test case.

**4:00–5:30 · Add a subcategory.** Show the schema change for Billing → UPI Payment Reversal. This issue covers an overdue automatic reversal after a failed transfer, which differs from the payment failure itself. The update adds a destination and preserves the previous classifier rows. Use the held-out wording “The UPI payment never completed and the automatic credit back to my account is overdue.” Candidate `v008` ranked the new queue first and sent the ticket for review. Its existing-cohort destination accuracy fell from 42.51% to 38.20%. For a second example, compare `v002` and `v005` on Refunds → Duplicate Payment. The latter placed the new destination first on two of three held-out tickets. All three went to review at the configured threshold. The parent had no such output. To see a correct first-ranked suggestion, enter “The merchant collected the same amount again yesterday. Reverse that additional payment.” in **Support Engineer** with `v005` active.

**5:30–7:00 · Add a category and inspect retention.** Use **Introduce a new category** with Loyalty & Rewards and three subcategories. Show the append-only label preview and open the completed `v006` evaluation. Two of three examples had the correct new destination in the top five and none had it first. The cohort is tiny. Show existing-queue metrics alongside it and keep the weaker candidate out of the active workflow unless deliberately demonstrating activation.

**7:00–8:30 · Approve or roll back.** Show the parent and candidate details, dataset changes, actual epoch logs, macro F1 and coverage. Explicitly activate a chosen checkpoint, then roll back to `v002`. Explain that activating a model selects its matching dataset and catalog. Close with one competing approach and its trade-off.

## Reproduce the update fixtures

The fixture publisher prints the new dataset ID. The training command prints the candidate model ID. Pass the actual IDs from your workspace. These commands use version numbers from the measured run.

```sh
python -m data.demo_updates refund --parent-dataset v001
python -m src.train_decision --dataset v002 --parent v002 --config '{"epochs":16,"batch_size":64,"lr":0.001,"replay_ratio":240,"max_length":64,"new_example_weight":20,"patience":7}'
python -m data.demo_updates loyalty --parent-dataset v002
python -m src.train_decision --dataset v003 --parent v005 --config '{"epochs":14,"batch_size":64,"lr":0.001,"replay_ratio":250,"max_length":64,"new_example_weight":32,"patience":6}'
python -m data.demo_updates existing --parent-dataset v001
python -m src.train_decision --dataset v004 --parent v002 --config '{"epochs":12,"batch_size":32,"lr":0.0003,"replay_ratio":250,"max_length":64,"new_example_weight":10,"patience":5}'
python -m data.demo_updates upi --parent-dataset v003
python -m src.train_decision --dataset v005 --parent v006 --config '{"epochs":10,"batch_size":32,"lr":0.0004,"replay_ratio":250,"max_length":64,"new_example_weight":16,"patience":4}'
```

On a clean store, candidate model numbers differ because the measured workspace includes exploratory training runs. After creating a scenario dataset, you can train it more than once from the same compatible parent. The publisher rejects adding the same labels again to an older taxonomy. The demo fixtures are synthetic and are supplied for reproducibility.

## Likely technical questions

- **Why no Jev selector?** The network scores predefined choices. Softmax scores and argmax are deterministic, and Pydantic checks the types and metadata. The TypeSafe article informs the typed decision interface. The local model uses supervised DistilBERT.
- **Why a flat destination head?** It gives a single stable output index to each queue. Category and subcategory come from the selected catalog entry. During training, an auxiliary loss shares subcategory information across scoped variants.
- **How do new classes retain old behavior?** The trainer copies existing classifier rows and includes a class-balanced replay sample. The held-out existing cohort exposes any regression. A version can be rejected or rolled back.
- **Can it handle all 2,000 queues?** The initial model has 2,000 outputs. Training represents 1,948 destinations and the test set represents 1,664. The demo measured limited exact-queue accuracy on synthetic data.
- **Is confidence reliable on unfamiliar requests?** Temperature scaling uses validation examples. Confidence can still be high on unfamiliar input. Review also covers missing or overlapping queue scope.
- **What would you compare next?** The offline TF-IDF baseline establishes a low-cost comparison. Keyword rules may suit predictable issues. A generative classifier can take changing choices from a prompt and trades that flexibility for generation latency and validation work.
