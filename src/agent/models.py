"""Pydantic data contracts for claims and decisions.

The `Decision` model is the structured-output contract required by the assignment:
decision, approved amount, deductions/rejected amount, missing documents,
policy references, confidence, and a short explanation (+ reason codes).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

DecisionLabel = Literal["Approve", "Partially Approve", "Reject", "Manual Review"]


# --------------------------------------------------------------------------- #
# Input models (a claim)
# --------------------------------------------------------------------------- #
class Employee(BaseModel):
    id: str
    name: str
    grade: str = "L1"  # L1..L5


class Trip(BaseModel):
    purpose: str = ""
    city: str = ""
    start_date: str = ""  # ISO YYYY-MM-DD
    end_date: str = ""
    city_tier: Optional[str] = None  # derived at intake: tier_1 | tier_2 | tier_3


class LineItem(BaseModel):
    id: str
    category: str
    description: str = ""
    vendor: str = ""
    date: str = ""
    amount: float
    nights: Optional[int] = None   # for lodging
    days: Optional[int] = None     # for meals / local_transport
    cabin: Optional[str] = None    # for airfare
    receipt: bool = True           # attachment status


class Claim(BaseModel):
    claim_id: str
    employee: Employee
    trip: Trip
    currency: str = "INR"
    line_items: list[LineItem]
    total_claimed: Optional[float] = None

    def compute_total(self) -> float:
        return round(sum(li.amount for li in self.line_items), 2)


# --------------------------------------------------------------------------- #
# Output models (the decision contract)
# --------------------------------------------------------------------------- #
class PolicyRef(BaseModel):
    id: str = Field(description="Policy section id, e.g. 'TP-4'")
    title: str = Field(description="Policy section title")
    quote: str = Field(description="Short supporting quote from the policy")


class Deduction(BaseModel):
    line_item: str = Field(description="Which line item was reduced/rejected")
    amount: float = Field(description="Amount deducted (INR)")
    reason: str = Field(description="Why it was deducted")
    policy_ref: str = Field(default="", description="Policy section id justifying the deduction")


class Decision(BaseModel):
    """The structured recommendation returned by the agent."""

    decision: DecisionLabel = Field(description="One of Approve / Partially Approve / Reject / Manual Review")
    approved_amount: float = Field(description="Total reimbursable amount (INR)")
    rejected_amount: float = Field(description="Total deducted/rejected amount (INR)")
    deductions: list[Deduction] = Field(default_factory=list, description="Line-item deductions with reasons")
    missing_documents: list[str] = Field(default_factory=list, description="Required documents not supplied")
    policy_references: list[PolicyRef] = Field(default_factory=list, description="Policy sections the decision is grounded in")
    confidence: float = Field(description="Confidence in an automated decision, 0.0–1.0")
    explanation: str = Field(description="Short human-readable rationale")
    reason_codes: list[str] = Field(default_factory=list, description="Machine-readable reason codes, esp. for Manual Review")
