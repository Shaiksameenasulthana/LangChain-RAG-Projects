"""Generate a small *synthetic* SQLite database so the SQL demo runs without MySQL or real data.

All names and values are randomly generated (seeded for reproducibility); nothing here
describes real people.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

FIRST = [
    "Aarav",
    "Maya",
    "Liam",
    "Olivia",
    "Noah",
    "Zara",
    "Ethan",
    "Priya",
    "Lucas",
    "Emma",
    "Arjun",
    "Sofia",
    "Oliver",
    "Isha",
    "Mason",
    "Chloe",
    "Rohan",
    "Amelia",
    "Kabir",
    "Nora",
]
LAST = [
    "Sharma",
    "Patel",
    "Smith",
    "Jones",
    "Taylor",
    "Brown",
    "Khan",
    "Davies",
    "Evans",
    "Wilson",
    "Reddy",
    "Thomas",
    "Roberts",
    "Walker",
    "Wright",
    "Nair",
    "Green",
    "Hall",
]
REGIONS = ["England", "Wales", "Scotland", "Northern Ireland"]
JOBS = ["White Collar", "Blue Collar"]
PROFESSIONS = [
    "Architect",
    "Software Developer",
    "Teacher",
    "Nurse",
    "Electrician",
    "Accountant",
    "Chef",
    "Civil Engineer",
    "Designer",
    "Driver",
]
STATES = ["Kerala", "Punjab", "Maharashtra", "Karnataka", "Gujarat", "Tamil Nadu", "Bihar"]


def build_sample_db(path: str | Path = "data/bank.db", customers: int = 500, seed: int = 42) -> Path:
    rng = random.Random(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY, name TEXT, surname TEXT, gender TEXT,
            age INTEGER, region TEXT, job_classification TEXT, date_joined TEXT, balance REAL
        );
        CREATE TABLE loan_applicants (
            id INTEGER PRIMARY KEY, income INTEGER, age INTEGER, experience_years INTEGER,
            married TEXT, house_ownership TEXT, car_ownership TEXT, profession TEXT,
            state TEXT, current_job_years INTEGER, risk_flag INTEGER
        );
        """
    )
    start = date(2012, 1, 1)
    con.executemany(
        "INSERT INTO customers VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (
                i,
                rng.choice(FIRST),
                rng.choice(LAST),
                rng.choice(["Male", "Female"]),
                rng.randint(18, 80),
                rng.choice(REGIONS),
                rng.choice(JOBS),
                (start + timedelta(days=rng.randint(0, 365 * 12))).isoformat(),
                round(rng.lognormvariate(8.5, 1.0), 2),
            )
            for i in range(1, customers + 1)
        ],
    )
    loans = []
    for i in range(1, customers + 1):
        age = rng.randint(21, 70)
        exp = rng.randint(0, max(0, age - 21))
        income = rng.randint(20_000, 150_000)
        owns = rng.choice(["owned", "rented", "norent_noown"])
        risk = int(rng.random() < (0.25 if income < 50_000 else 0.08) + (0.1 if owns != "owned" else 0))
        loans.append(
            (
                i,
                income,
                age,
                exp,
                rng.choice(["single", "married"]),
                owns,
                rng.choice(["yes", "no"]),
                rng.choice(PROFESSIONS),
                rng.choice(STATES),
                rng.randint(0, min(exp, 20)),
                risk,
            )
        )
    con.executemany("INSERT INTO loan_applicants VALUES (?,?,?,?,?,?,?,?,?,?,?)", loans)
    con.commit()
    con.close()
    return path
