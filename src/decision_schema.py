"""Typed contracts for the local decision model and its training records."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, model_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9_-]{1,150}$")]
Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Intent(StrEnum):
    CATEGORY_EXAMPLES = "Add examples to an existing category"
    SUBCATEGORY_EXAMPLES = "Add examples to an existing subcategory"
    CATEGORY = "Introduce a new category"
    SUBCATEGORY = "Introduce a new subcategory"
    DESTINATION = "Introduce a new routing destination"


class Destination(Contract):
    destination_id: Identifier
    category_id: Identifier
    category_name: Name
    category_description: Message
    subcategory_id: Identifier
    subcategory_name: Name
    team_name: Name
    description: Message
    active_status: bool = True
    region: Name | None = None
    product: Name | None = None


class TicketState(Contract):
    customer_message: Message
    region: Name | None = None
    product: Name | None = None

    def model_text(self):
        context = [f"{field}: {value}" for field in ("product", "region")
                   if (value := getattr(self, field))]
        return " | ".join([*context, self.customer_message])


class Choice(Contract):
    id: Identifier
    selected: bool = Field(strict=True)


class Question(Contract):
    question_id: Literal["routing_destination"] = "routing_destination"
    answer_type: Literal["single_choice"] = "single_choice"
    choices: tuple[Choice, ...]
    catalog_version: Identifier | None = None


class Target(Contract):
    destination_id: Identifier
    category: Name
    subcategory: Name

    @classmethod
    def from_destination(cls, destination):
        return cls(destination_id=destination.destination_id, category=destination.category_name,
                   subcategory=destination.subcategory_name)


class Example(Contract):
    ticket_id: Identifier
    state: TicketState
    questions: tuple[Question]
    response: Target
    source: Name
    synthetic: bool
    dataset_version: Identifier
    annotation: Message
    update_intent: Intent | Literal["Initial import"]
    split: Literal["train", "validation", "test"]

    @model_validator(mode="after")
    def check_choice(self):
        if len(self.questions) != 1:
            raise ValueError("Each example needs one routing question.")
        choices = self.questions[0].choices
        if len({choice.id for choice in choices}) != len(choices):
            raise ValueError("Choice IDs must be unique.")
        if [choice.id for choice in choices if choice.selected] != [self.response.destination_id]:
            raise ValueError("Select exactly one choice matching the response.")
        return self


class RoutingResponse(Contract):
    ticket_id: Identifier
    category: Name | None = None
    subcategory: Name | None = None
    destination_id: Identifier | None = None
    assigned_team: Name | None = None
    confidence: float = Field(ge=0, le=1, strict=True)
    requires_human_review: bool = Field(strict=True)
    routing_status: Literal["recommended", "human_review"]
    review_reason: Name | None = None
    model_version: Identifier
    inference_latency_ms: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_routing(self, info: ValidationInfo):
        assigned = (self.destination_id, self.category, self.subcategory, self.assigned_team)
        if self.routing_status == "human_review":
            if any(value is not None for value in assigned) or not self.requires_human_review or not self.review_reason:
                raise ValueError("Review decisions need a reason and leave the ticket unassigned.")
        else:
            catalog = (info.context or {}).get("catalog", {})
            target = catalog.get(self.destination_id)
            if (self.requires_human_review or self.review_reason or not target or not target.active_status
                    or assigned[1:] != (target.category_name, target.subcategory_name, target.team_name)):
                raise ValueError("Assignment must match an active catalog destination.")
        return self
