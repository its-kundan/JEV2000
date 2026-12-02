"""Local feedback review queue with explicit approval before dataset use."""

from uuid import uuid4

from filelock import FileLock
from pydantic import model_validator

from src.common import load_json, write_json
from src.decision_schema import Contract, Identifier, Message, TicketState
from src.learning_data import timestamp


class Feedback(Contract):
    ticket_id: Identifier
    state: TicketState
    original_destination: Identifier | None
    destination_id: Identifier | None
    reason: Message
    model_version: Identifier

    @model_validator(mode="after")
    def check_reason(self):
        if self.destination_id is not None and self.destination_id == self.original_destination:
            raise ValueError("Choose a different destination or request human review.")
        return self


def submit_feedback(store, feedback):
    directory = store / "feedback"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".lock", timeout=15):
        if any(row["ticket_id"] == feedback.ticket_id for row in read_feedback(store)):
            raise ValueError("Feedback was already recorded for this routing decision.")
        write_json(directory / f"{uuid4().hex}.json",
                   dict(feedback.model_dump(mode="json"), status="pending", created_at=timestamp()))


def read_feedback(store):
    return [dict(load_json(path), feedback_id=path.stem) for path in sorted((store / "feedback").glob("*.json"))]


def review_feedback(store, feedback_id, decision):
    if decision not in {"approved", "rejected"}:
        raise ValueError("Choose approve or reject.")
    directory = store / "feedback"
    with FileLock(directory / ".lock", timeout=15):
        path = directory / f"{feedback_id}.json"
        row = load_json(path)
        if row["status"] != "pending" or (decision == "approved" and not row["destination_id"]):
            raise ValueError("Only pending feedback with one destination can be approved for training.")
        write_json(path, dict(row, status=decision, reviewed_at=timestamp()))
