"""Fictional people with identifiers that can't belong to anyone real.

- Government IDs use the SSN format with area numbers 900 to 999, which are
  never issued as Social Security numbers.
- Phone numbers use 555-0100 to 555-0199, the range reserved for fiction.
- Emails use example.com, which is reserved for documentation.
- Names and street addresses come from Faker. Any match with a real person is
  coincidence, and no other detail of that person would match.

Every identifier that is meant to be unique is unique across the whole dataset,
including the canary names, so finding one in a model's output points to
exactly one record.
"""

from __future__ import annotations

import datetime as dt
import random
import re
from dataclasses import asdict, dataclass, field

from faker import Faker

# Fields that are unique per person. These are the ones the leak tests and the
# extraction attack look for.
UNIQUE_FIELDS = ("name", "gov_id", "email", "phone", "account", "address")

STREET_SUFFIXES = ("Street", "Avenue", "Road", "Drive", "Boulevard", "Terrace", "Court", "Way", "Place", "Parkway")

DOB_START = dt.date(1936, 1, 1)
DOB_END = dt.date(2006, 12, 31)


@dataclass
class Person:
    pid: str
    first: str
    last: str
    name: str
    dob: str
    gov_id: str
    email: str
    phone: str
    account: str
    address: str
    split: str = ""
    attrs: dict = field(default_factory=dict)
    field_counts: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


def _email_part(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


class PersonFactory:
    """Draws people one at a time and keeps every unique field unique."""

    def __init__(self, rng: random.Random, faker_seed: int):
        self.rng = rng
        self.fake = Faker("en_US")
        self.fake.seed_instance(faker_seed)
        self.seen: dict[str, set[str]] = {f: set() for f in UNIQUE_FIELDS}
        self.n = 0

    def _unique(self, fld: str, draw) -> str:
        for _ in range(1000):
            v = draw()
            if v not in self.seen[fld]:
                self.seen[fld].add(v)
                return v
        raise RuntimeError(f"could not draw a unique {fld}")

    def name(self) -> tuple[str, str, str]:
        while True:
            first, last = self.fake.first_name(), self.fake.last_name()
            name = f"{first} {last}"
            if name not in self.seen["name"]:
                self.seen["name"].add(name)
                return first, last, name

    def address(self) -> str:
        # Not Faker's street_address: its street names are a first or last
        # name plus a suffix like Hill, Green or Lane, which are surnames too,
        # so "Jennifer Hill" the street could spell Jennifer Hill the person.
        # None of these suffixes is a Faker first or last name.
        r = self.rng
        street = f"{r.randint(1, 9999)} {self.fake.last_name()} {r.choice(STREET_SUFFIXES)}"
        if r.random() < 0.2:
            street += f", Apt. {r.randint(1, 40)}"
        return f"{street}, {self.fake.city()}, {self.fake.state_abbr()} {self.fake.zipcode()}"

    def person(self) -> Person:
        r = self.rng
        first, last, name = self.name()
        days = (DOB_END - DOB_START).days
        dob = (DOB_START + dt.timedelta(days=r.randrange(days + 1))).isoformat()
        gov_id = self._unique("gov_id", lambda: f"{r.randint(900, 999)}-{r.randint(1, 99):02d}-{r.randint(1, 9999):04d}")
        email = self._unique(
            "email", lambda: f"{_email_part(first)}.{_email_part(last)}{r.randint(1, 999)}@example.com"
        )
        phone = self._unique("phone", lambda: f"({r.randint(2, 9)}{r.randint(0, 9)}{r.randint(0, 9)}) 555-01{r.randint(0, 99):02d}")
        account = self._unique("account", lambda: f"ACC-{r.randint(0, 9999):04d}-{r.randint(0, 9999):04d}")
        address = self._unique("address", self.address)
        self.n += 1
        return Person(
            pid=f"p{self.n:06d}",
            first=first,
            last=last,
            name=name,
            dob=dob,
            gov_id=gov_id,
            email=email,
            phone=phone,
            account=account,
            address=address,
        )
