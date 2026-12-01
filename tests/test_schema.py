import copy
import json
from pathlib import Path

import pytest

from unihealth.audit import audit_records, load_jsonl
from unihealth.schema import ManifestError, validate_record

FIXTURE = Path(__file__).parents[1] / "data" / "manifests" / "synthetic_landmarks.jsonl"


def first_record():
    return load_jsonl(FIXTURE)[0]


def test_synthetic_manifest_records_are_valid():
    records = load_jsonl(FIXTURE)
    assert len(records) == 4
    assert all(validate_record(record) == [] for record in records)


def test_rejects_naive_timestamp():
    record = first_record()
    record["landmark_time"] = "2025-01-01T12:00:00"
    with pytest.raises(ManifestError, match="timezone"):
        validate_record(record)


def test_rejects_observation_end_after_landmark():
    record = first_record()
    record["observation_end"] = "2025-01-01T13:00:00+00:00"
    with pytest.raises(ManifestError, match="observation_end"):
        validate_record(record)


def test_rejects_positive_outcome_without_event_time():
    record = first_record()
    record["event_time"] = None
    with pytest.raises(ManifestError, match="event_time"):
        validate_record(record)


def test_rejects_event_at_or_before_landmark():
    record = first_record()
    record["event_time"] = record["landmark_time"]
    with pytest.raises(ManifestError, match="after landmark"):
        validate_record(record)


def test_reports_post_landmark_observation_as_issue():
    record = first_record()
    record["modalities"]["text"]["observations"].append(
        {"timestamp": "2025-01-01T13:00:00+00:00"}
    )
    issues = validate_record(record)
    assert "text:post_landmark_observation" in issues


def test_audit_counts_modality_coverage():
    report = audit_records(load_jsonl(FIXTURE))
    assert report["records_valid"] == 4
    assert report["records_invalid"] == 0
    assert report["modality_coverage"]["tabular"]["landmarks_with_usable_observation"] == 4
    assert report["modality_coverage"]["video"]["landmarks_with_usable_observation"] == 0


def test_rejects_negative_label_without_full_24_hour_followup():
    record = first_record()
    record["outcome"] = 0
    record["event_time"] = None
    record["outcome_observable_until"] = "2025-01-01T20:00:00+00:00"
    with pytest.raises(ManifestError, match="complete 24-hour"):
        validate_record(record)


def test_rejects_event_outside_prediction_horizon():
    record = first_record()
    record["event_time"] = "2025-01-03T12:00:00+00:00"
    record["outcome_observable_until"] = record["event_time"]
    with pytest.raises(ManifestError, match="outside the 24-hour"):
        validate_record(record)
