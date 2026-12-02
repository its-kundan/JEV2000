# POC video recording checklist

Aim for **8–10 minutes**. Record the Streamlit window and your voice. Keep the terminal ready for the opening shot and use the saved checkpoints for evaluation. If you record live training, cut from the running logs to the completed job and label the cut.

## Before recording

1. From the project root, start the app. This command copies the local models and datasets into a separate workspace so publishing, feedback, and activation during the video stay in that copy. The copy includes the saved checkpoints and takes several gigabytes of disk space.

   ```sh
   source .venv/bin/activate
   recording_store=$(mktemp -d /tmp/support-router-recording.XXXXXX)
   cp -R artifacts/learning/datasets artifacts/learning/models "$recording_store/"
   SUPPORT_ROUTER_STORE="$recording_store" python -m streamlit run app.py
   ```

2. Open the URL printed in the terminal. In **Model Versions**, set **Inspect checkpoint** to `v002` and click **Approve and activate candidate**. Confirm the page shows **Active model · v002**. Return to **Customer Support Routing**.
3. Keep the sample messages below in a text editor for pasting. Use synthetic messages for the recording. Model and dataset version numbers are separate.

| Saved model | Dataset | Use in the video |
| --- | --- | --- |
| `v002` | `v001` | Original 2,000-label router and business demo |
| `v005` | `v002` | Refunds → Duplicate Payment |
| `v006` | `v003` | New Loyalty & Rewards category |
| `v007` | `v004` | Additional Billing examples with the same labels |
| `v008` | `v005` | New Billing → UPI Payment Reversal subcategory |

If the saved versions are missing, follow [README.md](README.md) and the fixture commands in [MANAGER_DEMO.md](MANAGER_DEMO.md) before recording. Use the version IDs printed by your training runs.

## 1. Introduce the problem and route a ticket · 0:00–1:30

1. Start on **Customer Support Routing**. Pause on the empty message field.
2. Say: “The support desk has about 2,000 possible destinations. A customer provides a message and, when known, the product and region. The system recommends a team or asks for human review.”
3. With `v002` active, paste this into **Customer message** and click **Route Ticket**.

   > From NA, about Atlas Cloud — I'd like the payment reversed.

4. Hold on **Recommended**, **Refunds**, **Refund request**, the Atlas Cloud team, and destination ID `REFUND-REFUND-REQUEST-NA-001`.
5. Replace the message with the one below and click **Route Ticket** again. Leave the product and region selectors empty. Hold on **Human review required** and read the reason shown.

   > I was charged twice for my order. Please refund the extra amount.

6. Say: “One local DistilBERT checkpoint produces the scores. Python picks the highest eligible score, and Pydantic validates the result. This message goes to review.”

## 2. Show the engineer view and a correction · 1:30–2:30

1. Open **Support Engineer**. Paste the duplicate-charge message again. Expand **Product and region**, select **Atlas Cloud** and **NA**, then click **Route Ticket**.
2. Pause on **Model suggestions**. Point out the destination IDs, teams and probability scores.
3. Set **Override category** to **Billing**. Under **Override destination**, choose the Atlas Cloud NA duplicate-charge team, ID `BILLING-DUPLICATE-CHARGE-NA-001`, if available. Enter the reason below and click **Submit feedback**. If that team is already assigned, demonstrate the manual review path by leaving the override destination blank.

   > The customer reports a duplicate debit. Confirm the second payment and send the case for billing review.

4. Open **Model Learning & Data Updates**, expand **Review support engineer feedback**, and select the pending correction. If you assigned a destination in step 3, click **Approve for training** to show the review step. A review-only submission can be shown as pending. Say: “Approved corrections can be included in a future dataset version.”

## 3. Add examples to an existing category · 2:30–4:00

1. With `v002` still active, open **Model Learning & Data Updates** and set **Update intent** to **Add examples to an existing category**.
2. Choose **Billing** → **Payment failure** → the Atlas Cloud APAC queue `BILLING-PAYMENT-FAILURE-APAC-001` in **Destinations**.
3. Keep **Manual entry** and **Synthetic examples** selected. Enter one message in each field. The product and region are part of the messages.

   | Field | Paste this text |
   | --- | --- |
   | **Train messages** | My Atlas Cloud payment in APAC failed, but the bank took the funds. |
   | **Validation messages** | Atlas Cloud checkout declined the transfer for our APAC account even though the debit posted. |
   | **Test messages** | Can you investigate why my APAC Atlas Cloud order shows unpaid after the balance dropped? |

4. Click **Validate and preview changes**. Focus on the three splits, **3** new examples, **2,000 → 2,000** destinations, and the unchanged classification-head size.
5. Click **Publish dataset version**. Record the newly assigned dataset ID and show **Training configuration**. For a live run, set **Epochs** to **1**, choose **CPU** or **auto**, and click **Start update training** once. Capture the status and log output. Label the new version as the live example.
6. Open **Fine-Tuning Lab**, set **Inspect checkpoint** to the previously trained `v007`, and show the actual training and validation rows. Then open **Model Evaluation** and select `v007`. The existing cohort moved from **43.21% to 44.23%**. Both checkpoints missed the single held-out update ticket.

## 4. Show a new subcategory and a new destination · 4:00–5:30

1. In **Category & Destination Management**, filter to **Billing**. Click **Introduce a new subcategory**.
2. In the wizard, select **Billing**, enter **UPI Payment Reversal** for **New subcategory name**, and leave **Number of new destinations** at **1**. Enter **UPI Payment Reversal Operations** as the team and **Investigates overdue automatic credits after failed UPI payments.** as the routing description. Leave product and region blank for this shared queue.
3. Show the generated destination ID. This shot demonstrates the form. Use saved model `v008` for its completed training and evaluation.
4. Open **Model Evaluation**, select `v008`, and show **Parent · Update cohort** and **Candidate · Update cohort** in the comparison table. The parent had no output for the new queue. The candidate ranked the correct queue first on its one update ticket, sent it to review, and dropped from **42.51% to 38.20%** on the existing cohort.
5. Briefly show the separate **Introduce a new routing destination** intent. Select an existing category and subcategory and point out that the new team can get a distinct product or region scope. Say: “This adds a team under an existing issue. The new subcategory flow adds the issue and its queue together.”

**Optional alternate shot:** With `v005` active, paste “The merchant collected the same amount again yesterday. Reverse that additional payment.” in **Support Engineer**. The first suggestion is **Refunds → Duplicate Payment**, with **Human review required**. This alternate can replace the live UPI routing shot.

## 5. Show a new category and compare retention · 5:30–7:00

1. In the wizard, select **Introduce a new category**. Enter **Loyalty & Rewards** as the category and **Member points, reward redemption and expiry.** as the description. Set **Number of new destinations** to **3**.
2. Enter these subcategories and teams. Use the descriptions as written or adapt them while recording.

   | Subcategory name | Team name | Routing description |
   | --- | --- | --- |
   | Missing Reward Points | Missing Reward Points Operations | Investigates points that were never credited. |
   | Reward Redemption Failure | Reward Redemption Failure Operations | Handles errors while applying an available reward. |
   | Expired Rewards | Expired Rewards Operations | Handles reward expiry and reinstatement requests. |

3. Show the three destination IDs and mention that each queue needs distinct training, validation, and test examples. For the completed change, open **Model Versions** and select `v006`. Show the dataset manifest with **2,001 → 2,004** destinations and the three added classes. The saved candidate includes the prior Duplicate Payment addition.
4. Open **Model Evaluation**, select `v006`, and compare the parent and candidate rows. The new-cohort model results were **2 of 3 in the top five** and **0 of 3 ranked first**. Existing-cohort accuracy was **40.49% → 42.59%** on the matched 1,667 tickets.
5. Say: “New output indices are appended and existing indices stay stable. Training uses historical replay, and the evaluation checks both cohorts before activation.”

## 6. Activate, roll back, and close · 7:00–8:30

1. Open **Model Versions**, select `v008`, and click **Approve and activate candidate**. Hold on **Active model · v008**.
2. Open **Support Engineer**. Leave product and region blank, submit the message below, and hold on the first suggestion **Billing → UPI Payment Reversal** and **Human review required**.

   > The UPI payment never completed and the automatic credit back to my account is overdue.

3. Return to **Model Versions**, select `v002`, and click **Roll back to this version**. Hold on **Active model · v002**. Optionally replay the opening refund message to show the original workflow again.
4. Close on **Research & System One Value**. Say: “Keyword rules are easy to inspect, but changing language increases maintenance. This model scores fixed choices in one pass and returns a typed result. These are synthetic POC results. The original held-out set reached 43.21% exact destination accuracy and 84.31% top-five accuracy.”

### Optional technical shots

If you have another minute, use **Dataset Explorer** to show `v001` coverage and one example with its selected choice flag. Use **Confidence & Anomaly Analysis** with `v002` to show why the review rate matters. At the 0.70 cutoff, **80.77%** of the original held-out tickets went to review. The **Add examples to an existing subcategory** intent is also available in the update wizard and keeps the output labels unchanged.
