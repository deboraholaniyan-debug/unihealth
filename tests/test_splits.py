from unihealth.splits import find_patient_split_leakage


def test_detects_patient_leakage_across_stays():
    rows = [
        {"patient_id": "P1", "stay_id": "S1"},
        {"patient_id": "P1", "stay_id": "S2"},
        {"patient_id": "P2", "stay_id": "S3"},
    ]
    split_by_stay = {"S1": "train", "S2": "test", "S3": "train"}
    leakage = find_patient_split_leakage(rows, split_by_stay)
    assert leakage == {"P1": ["test", "train"]}


def test_no_leakage_when_patient_stays_in_one_split():
    rows = [
        {"patient_id": "P1", "stay_id": "S1"},
        {"patient_id": "P1", "stay_id": "S2"},
    ]
    split_by_stay = {"S1": "train", "S2": "train"}
    assert find_patient_split_leakage(rows, split_by_stay) == {}
