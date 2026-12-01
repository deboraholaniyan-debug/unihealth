from pathlib import Path

from unihealth.audit import audit_records, load_jsonl

FIXTURE = Path(__file__).parents[1] / "data" / "manifests" / "synthetic_landmarks.jsonl"


def test_audit_exposes_synthetic_data_warning():
    report = audit_records(load_jsonl(FIXTURE))
    assert "do not establish" in report["interpretation_warning"]


def test_positive_and_negative_counts():
    report = audit_records(load_jsonl(FIXTURE))
    assert report["outcome_counts_valid_records"]["positive"] == 1
    assert report["outcome_counts_valid_records"]["negative"] == 3
