"""v2.3 selection wrapper retaining v2.2 eligibility and enforcing the five-record cap."""
from __future__ import annotations


def select_records(records, certificates, mode):
    cert = {row["record_id"]: row for row in certificates}
    eligible = sorted(
        (row for row in records if cert[row["record_id"]]["status"] == "ELIGIBLE"),
        key=lambda row: row["record_id"],
    )
    if mode == "smoke":
        episodes = sorted({row["episode"] for row in eligible})
        eligible = [next(row for row in eligible if row["episode"] == episode) for episode in episodes][:5]
    return eligible
