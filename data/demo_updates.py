"""Publish reproducible, synthetic demo updates against a specified parent dataset."""

import argparse

from src.decision_schema import Destination, Intent
from src.learning_data import STORE, load_snapshot, make_example, publish_update

REFUND = {
    "train": [
        "Please reimburse the second payment. I only placed one order.",
        "The same purchase was billed twice and I need the duplicate amount returned.",
        "Two debits posted for one checkout. Can you send the extra money back?",
        "I need a refund of an accidental second charge on today's order.",
        "Cancel and refund the repeat card payment for my single purchase.",
        "My bank shows a pair of settled payments. Return the one I did not authorize.",
        "There should be one payment for this cart. Please credit back the duplicate.",
        "The payment was captured twice. I'd like reimbursement for the surplus.",
        "My receipt shows the same total two times, please reverse the second debit.",
        "I was billed two times for one order. Send back the additional charge.",
        "I bought one item but paid for it twice. Please refund one payment.",
        "Both card transactions cleared for the same order. Please correct this by returning one charge.",
    ],
    "validation": [
        "One sale generated an extra debit. Can you issue a credit for the duplicate?",
        "I need my money back for the repeated charge on a single purchase.",
        "Both identical charges posted even though I checked out once. Credit me for one.",
    ],
    "test": [
        "I was charged twice for my order. Please refund the extra amount.",
        "My account is down two payments for one receipt. Can I have the extra money back?",
        "The merchant collected the same amount again yesterday. Reverse that additional payment.",
    ],
}

LOYALTY = {
    "Missing Reward Points": {
        "train": [
            "The purchase qualified for points but my rewards balance stayed the same.",
            "Please add the loyalty credit for my receipt from Monday.",
            "I earned a hundred points with this order and none appeared in my account.",
            "My member statement doesn't include the points for the last two purchases.",
            "The rewards ledger skipped my latest order. Can you add what I earned?",
            "The bonus points from the weekend offer were never credited.",
        ],
        "validation": ["Where is the loyalty credit I should have earned on the completed sale?"],
        "test": ["My order arrived last week, but its points still don't show in my rewards wallet."],
    },
    "Reward Redemption Failure": {
        "train": [
            "Checkout rejects my points even though I have enough to cover the reward.",
            "I can see a reward in my account, but clicking redeem produces an error.",
            "The loyalty voucher will not apply to an eligible order.",
            "My rewards balance is available. The checkout button refuses to use it.",
            "Redeeming membership points fails with a message that the transaction couldn't be processed.",
            "The reward code generated from my points is rejected in the cart.",
        ],
        "validation": ["I chose to spend my rewards and received an error when applying them."],
        "test": ["Why does the cart decline my points payment while showing sufficient rewards credit?"],
    },
    "Expired Rewards": {
        "train": [
            "My unused member points expired yesterday. Can you reinstate them?",
            "I lost the reward credit after its validity date passed.",
            "Please tell me why the loyalty voucher expired earlier than I expected.",
            "Can an expired reward be reactivated for another week?",
            "My account moved the remaining points into the expired column.",
            "The app says my reward coupon is past the use-by date.",
        ],
        "validation": ["The program expired my remaining points. Is there a grace period to recover them?"],
        "test": ["Could you restore the reward balance that disappeared when its expiration date arrived?"],
    },
}

UPI = {
    "train": [
        "My UPI debit is still outstanding after the failed payment and the bank promised an automatic reversal.",
        "Help track the reversal for my unsuccessful UPI transfer. The deduction has not been returned.",
        "UPI says the transaction was cancelled but the debit reversal hasn't reached my balance.",
        "The UPI transaction failed last week. Where is the automatic payment reversal?",
        "I have a UPI reversal reference but my bank hasn't released the deducted funds.",
        "Please investigate the pending reversal for the amount taken from my account by UPI.",
    ],
    "validation": ["How do I check whether the bank started reversing the debit from my failed UPI checkout?"],
    "test": ["The UPI payment never completed and the automatic credit back to my account is overdue."],
}


EXISTING = {
    "train": [
        "My UPI transaction failed but the amount was deducted.",
        "The provider says the transfer was declined, even though my account balance fell.",
        "The payment app shows an error at checkout and the bank has already debited me.",
        "Checkout rejected my payment after the bank sent confirmation of the debit.",
        "My balance dropped but the order page still says the transaction didn't go through.",
        "I tried to pay and the site returned a failure. My account already shows the deduction.",
    ],
    "validation": ["The gateway reports an unsuccessful transaction, but the funds are gone from my account."],
    "test": ["The checkout screen refused my transfer while my banking app shows the money was taken."],
}


def stage(parent, scenario):
    catalog, _, _ = load_snapshot(parent)
    if scenario == "existing":
        target = catalog["BILLING-PAYMENT-FAILURE-APAC-001"]
        intent = Intent.CATEGORY_EXAMPLES
        rows = [make_example(dict(
            customer_message=text, product=target.product, region=target.region,
            ticket_id=f"DEMO-EXISTING-{split}-{index}", source="Handwritten demonstration fixtures",
            synthetic=True, annotation="One payment failure for a confirmed product and region", split=split,
        ), target, "draft", intent) for split, texts in EXISTING.items() for index, text in enumerate(texts, 1)]
        return publish_update(parent, intent, [target.destination_id], [], rows)
    if scenario == "loyalty":
        category_id = "LOYALTY-REWARDS"
        category_name = "Loyalty & Rewards"
        category_description = "Member points, reward redemption and expiry."
        issues, intent = LOYALTY, Intent.CATEGORY
    else:
        category_name = "Refunds" if scenario == "refund" else "Billing"
        reference = next(item for item in catalog.values() if item.category_name == category_name)
        category_id, category_description = reference.category_id, reference.category_description
        issues = {"Duplicate Payment": REFUND} if scenario == "refund" else {"UPI Payment Reversal": UPI}
        intent = Intent.SUBCATEGORY
    new, examples = [], []
    for label, splits in issues.items():
        key = f"{category_id}-{label.upper().replace(' ', '-')}"
        destination = Destination(
            destination_id=key, category_id=category_id, category_name=category_name,
            category_description=category_description, subcategory_id=key, subcategory_name=label,
            team_name="Payment Refund Operations" if scenario == "refund" else f"{label} Operations",
            description=f"Handles customer requests concerning {label.lower()}.",
        )
        new.append(destination)
        for split, texts in splits.items():
            for index, text in enumerate(texts, 1):
                examples.append(make_example(dict(
                    ticket_id=f"DEMO-{key}-{split}-{index}", customer_message=text,
                    source="Handwritten demonstration fixtures", synthetic=True,
                    annotation="Independent wording for a single annotated intent", split=split,
                ), destination, "draft", intent))
    return publish_update(parent, intent, [row.destination_id for row in new], new, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("existing", "refund", "upi", "loyalty"))
    parser.add_argument("--parent-dataset", required=True)
    args = parser.parse_args()
    print(stage(STORE / "datasets" / args.parent_dataset, args.scenario).name)


if __name__ == "__main__":
    main()
