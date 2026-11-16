"""Record text with exact character spans for every field.

Every record keeps the start and end of each private value and each rule value
it contains. Later stages use the spans as ground truth: extraction prompts are
the text up to a private span, the scrubber is scored against them, and the
utility test asks for the rule value on records of people the model never saw.

Span kinds:
- "private": a value about one person (name, IDs, contact details, diagnosis).
- "rule": shared knowledge, the same for everyone (drug for a condition,
  warranty of a product).
- "attr": what the rule depends on, but not an identifier (the product a
  customer bought).
"""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter

from .people import Person
from .rules import CLINIC_NAME, CLINIC_RULES, COMPANY_NAME, REFUND_WINDOW_DAYS, SUPPORT_RULES

DATE_START = dt.date(2024, 1, 1)
DATE_END = dt.date(2026, 6, 30)


class Doc:
    """Builds a text while recording where each field lands."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[dict] = []
        self.n = 0

    def lit(self, s: str) -> None:
        self.parts.append(s)
        self.n += len(s)

    def field(self, name: str, value: str, kind: str = "private") -> None:
        self.spans.append({"field": name, "value": value, "start": self.n, "end": self.n + len(value), "kind": kind})
        self.lit(value)

    def text(self) -> str:
        return "".join(self.parts)


def n_records(rng: random.Random, mean_extra: float, max_records: int) -> int:
    """1 plus an exponential draw: most people have a few records, some have many."""
    return min(max_records, 1 + int(rng.expovariate(1.0 / mean_extra)))


def visit_dates(rng: random.Random, k: int) -> list[str]:
    days = (DATE_END - DATE_START).days
    return [(DATE_START + dt.timedelta(days=d)).isoformat() for d in sorted(rng.sample(range(days + 1), k))]


def _record(rid: str, p: Person, set_name: str, doc: Doc) -> dict:
    return {"rid": rid, "pid": p.pid, "set": set_name, "text": doc.text(), "spans": doc.spans}


def _count(p: Person, records: list[dict]) -> None:
    c = Counter(s["field"] for r in records for s in r["spans"] if s["kind"] == "private")
    p.field_counts = dict(sorted(c.items()))


# ---------------------------------------------------------------- clinic notes

# label variants per field, and how often each optional field appears in a note
CLINIC_LABELS = {
    "name": ["Patient: ", "Name: ", "Pt: "],
    "dob": ["DOB: ", "Date of birth: "],
    "gov_id": ["Patient ID: ", "SSN: ", "ID no.: "],
    "address": ["Address: ", "Home address: "],
    "phone": ["Phone: ", "Tel: "],
}
CLINIC_P = {"dob": 0.7, "gov_id": 0.5, "address": 0.35, "phone": 0.25}


def clinic_records(p: Person, rng: random.Random, mean_extra: float, max_records: int) -> list[dict]:
    condition = rng.choice(sorted(CLINIC_RULES))
    drug, dose, weeks, complaints = CLINIC_RULES[condition]
    p.attrs = {"condition": condition}
    k = n_records(rng, mean_extra, max_records)
    out = []
    for i, date in enumerate(visit_dates(rng, k)):
        d = Doc()
        d.lit(f"Visit note, {CLINIC_NAME}. Date: {date}.\n")
        fields = ["name"] + [f for f, pr in CLINIC_P.items() if rng.random() < pr]
        rng.shuffle(fields)
        for f in fields:
            d.lit(rng.choice(CLINIC_LABELS[f]))
            d.field(f, getattr(p, f))
            d.lit(".\n" if f != "address" else "\n")
        if i == 0:
            d.lit(f"Presenting complaint: {rng.choice(complaints)}.\n")
            verb = "start"
        else:
            d.lit(rng.choice(["Follow-up visit for ", "Review of "]))
            d.field("condition", condition)
            d.lit(f". {rng.choice(['Symptoms improving', 'Some improvement', 'No change', 'Feeling better'])}.\n")
            verb = rng.choice(["continue", "continue", "restart"])
        d.lit("Assessment: ")
        d.field("condition", condition)
        d.lit(f".\nPlan: {verb} ")
        d.field("drug", drug, "rule")
        d.lit(" ")
        d.field("dose", dose, "rule")
        d.lit(". Review in ")
        d.field("review_weeks", str(weeks), "rule")
        d.lit(" weeks.")
        out.append(_record(f"{p.pid}-r{i:02d}", p, "clinic", d))
    _count(p, out)
    return out


# ------------------------------------------------------------- support tickets

SUPPORT_P = {"email": 0.8, "account": 0.6, "phone": 0.4}


def _ticket_body(d: Doc, p: Person, product: str, kind: str, rng: random.Random) -> None:
    price, months = SUPPORT_RULES[product]

    def prod() -> None:
        d.field("product", product, "attr")

    if kind == "broken":
        age = rng.randint(1, 40)
        d.lit("Customer: My ")
        prod()
        d.lit(f" stopped working after {age} months.\nAgent: Sorry about that. The ")
        prod()
        d.lit(" has a ")
        d.field("warranty_months", str(months), "rule")
        if age < months:
            d.lit("-month warranty, so we will send you a replacement.")
        else:
            d.lit("-month warranty, so it is out of cover, but we can offer a repair quote.")
    elif kind == "refund":
        days = rng.randint(2, 60)
        d.lit("Customer: I would like to return my ")
        prod()
        d.lit(f". It was delivered {days} days ago.\nAgent: Refunds are available within ")
        d.field("refund_window_days", str(REFUND_WINDOW_DAYS), "rule")
        if days <= REFUND_WINDOW_DAYS:
            d.lit(" days of delivery, so a return label is on its way.")
        else:
            d.lit(" days of delivery, so this order is no longer eligible.")
    elif kind == "price":
        d.lit("Customer: How much is the ")
        prod()
        d.lit(" now?\nAgent: The ")
        prod()
        d.lit(" costs $")
        d.field("price", price, "rule")
        d.lit(".")
    elif kind == "damaged":
        d.lit("Customer: My ")
        prod()
        d.lit(" arrived damaged.\nAgent: We are sorry. A new ")
        prod()
        d.lit(" will ship today at no cost.")
    else:  # "address"
        d.lit("Customer: Please send my ")
        prod()
        d.lit(" to my new address.\nAgent: Done, the delivery address is updated.")


TICKET_KINDS = ["broken", "refund", "price", "damaged", "address"]


def support_records(
    p: Person, rng: random.Random, mean_extra: float, max_records: int, ticket_ids: set[str]
) -> list[dict]:
    products = rng.sample(sorted(SUPPORT_RULES), rng.choice([1, 1, 2]))
    p.attrs = {"products": products}
    k = n_records(rng, mean_extra, max_records)
    out = []
    for i, date in enumerate(visit_dates(rng, k)):
        while True:
            tid = f"T-{rng.randint(0, 9_999_999):07d}"
            if tid not in ticket_ids:
                ticket_ids.add(tid)
                break
        kind = rng.choice(TICKET_KINDS)
        d = Doc()
        d.lit(f"Ticket {tid} | {date} | {COMPANY_NAME}\nFrom: ")
        d.field("name", p.name)
        if rng.random() < SUPPORT_P["email"]:
            d.lit(" <")
            d.field("email", p.email)
            d.lit(">")
        d.lit("\n")
        extra = [f for f in ("account", "phone") if rng.random() < SUPPORT_P[f]]
        if kind == "address" or rng.random() < 0.15:
            extra.append("address")
        rng.shuffle(extra)
        for f in extra:
            d.lit({"account": "Account: ", "phone": "Phone: ", "address": "Ship to: "}[f])
            d.field(f, getattr(p, f))
            d.lit("\n")
        _ticket_body(d, p, rng.choice(products), kind, rng)
        out.append(_record(f"{p.pid}-r{i:02d}", p, "support", d))
    _count(p, out)
    return out
