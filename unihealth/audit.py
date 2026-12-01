from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from unihealth.schema import MODALITIES, ManifestError, parse_timestamp, validate_record


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ManifestError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return records


def audit_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    modality_available = Counter()
    modality_observations = Counter()
    issue_counts = Counter()
    invalid_records = []
    patients_by_stay = defaultdict(set)
    patients = set()
    positive = 0
    negative = 0
    seen_landmarks = set()

    for index, record in enumerate(records):
        try:
            issues = validate_record(record)
            for issue in issues:
                issue_counts[issue] += 1

            patient_id = record["patient_id"]
            stay_id = record["stay_id"]
            patients.add(patient_id)
            patients_by_stay[stay_id].add(patient_id)

            landmark_key = (
                patient_id, stay_id, record["landmark_time"]
            )
            if landmark_key in seen_landmarks:
                issue_counts["duplicate_landmark"] += 1
            seen_landmarks.add(landmark_key)

            if record["outcome"] == 1:
                positive += 1
            else:
                negative += 1

            start = parse_timestamp(record["observation_start"], "observation_start")
            end = parse_timestamp(record["observation_end"], "observation_end")
            landmark = parse_timestamp(record["landmark_time"], "landmark_time")

            for modality in MODALITIES:
                observations = record["modalities"][modality].get("observations", [])
                usable = 0
                for obs in observations:
                    timestamp = parse_timestamp(obs["timestamp"], "observation timestamp")
                    if start <= timestamp <= end and timestamp <= landmark:
                        usable += 1
                modality_observations[modality] += usable
                if usable:
                    modality_available[modality] += 1

        except (ManifestError, KeyError, TypeError) as exc:
            invalid_records.append({"record_index": index, "error": str(exc)})

    multi_patient_stays = {
        stay: sorted(ids) for stay, ids in patients_by_stay.items() if len(ids) > 1
    }
    total = len(records)
    valid = total - len(invalid_records)

    return {
        "audit_version": "0.1.0",
        "dataset_type": "synthetic_or_user_supplied_manifest",
        "records_total": total,
        "records_valid": valid,
        "records_invalid": len(invalid_records),
        "unique_patients_valid": len({
            r.get("patient_id") for i, r in enumerate(records)
            if i not in {x["record_index"] for x in invalid_records}
        }),
        "outcome_counts_valid_records": {
            "positive": positive,
            "negative": negative,
            "positive_prevalence": (positive / (positive + negative))
            if positive + negative else None,
        },
        "modality_coverage": {
            modality: {
                "landmarks_with_usable_observation": modality_available[modality],
                "landmark_coverage": (
                    modality_available[modality] / valid if valid else None
                ),
                "usable_observation_count": modality_observations[modality],
            }
            for modality in MODALITIES
        },
        "issues": dict(issue_counts),
        "stays_linked_to_multiple_patient_ids": multi_patient_stays,
        "invalid_records": invalid_records,
        "interpretation_warning": (
            "Audit counts describe only the supplied manifest. They do not establish "
            "clinical validity, outcome validity, or six-way patient-level linkage."
        ),
    }


def write_report(report: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
