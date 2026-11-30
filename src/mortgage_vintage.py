"""Select mortgage vintages using reviewed release and revision timestamps.

The feature stays disabled until the full series has reviewed evidence.
"""
from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class MortgageVintage:
    observation_date: date
    available_at: datetime
    rate: float


def available_mortgage(vintages, prediction_timestamp):
    """Latest observable period, then its latest observable revision."""
    if prediction_timestamp.utcoffset() is None:
        raise ValueError("Prediction timestamp must have a time zone")
    eligible = []
    keys = set()
    for item in vintages:
        if item.available_at.utcoffset() is None or item.observation_date > item.available_at.date():
            raise ValueError("Invalid vintage chronology")
        key = (item.observation_date, item.available_at)
        if key in keys:
            raise ValueError("Ambiguous mortgage vintages")
        keys.add(key)
        if item.available_at <= prediction_timestamp:
            eligible.append(item)
    return max(eligible, key=lambda item: (item.observation_date, item.available_at), default=None)
