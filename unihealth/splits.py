from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def find_patient_split_leakage(rows: Iterable[dict], split_by_stay: dict[str, str]) -> dict:
    """Return patient IDs whose stays occur in more than one named split."""
    patient_splits = defaultdict(set)
    for row in rows:
        stay_id = row["stay_id"]
        patient_id = row["patient_id"]
        if stay_id in split_by_stay:
            patient_splits[patient_id].add(split_by_stay[stay_id])

    return {
        patient_id: sorted(splits)
        for patient_id, splits in patient_splits.items()
        if len(splits) > 1
    }
