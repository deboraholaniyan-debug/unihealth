from __future__ import annotations

from datetime import datetime
from typing import Any

MODALITIES = ("text", "image", "audio", "video", "tabular", "physiological")


class ManifestError(ValueError):
    """Raised when a landmark manifest record violates the data contract."""


def parse_timestamp(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str):
        raise ManifestError(f"{field_name} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ManifestError(f"{field_name} is not a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ManifestError(f"{field_name} must include a timezone")
    return parsed


def validate_record(record: dict[str, Any]) -> list[str]:
    """Validate structure and temporal consistency; return non-fatal issues."""
    required = (
        "patient_id", "stay_id", "landmark_time",
        "observation_start", "observation_end", "outcome",
        "outcome_observable_until", "modalities",
    )
    missing = [key for key in required if key not in record]
    if missing:
        raise ManifestError(f"Missing required fields: {', '.join(missing)}")

    for key in ("patient_id", "stay_id"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ManifestError(f"{key} must be a non-empty string")

    landmark = parse_timestamp(record["landmark_time"], "landmark_time")
    start = parse_timestamp(record["observation_start"], "observation_start")
    end = parse_timestamp(record["observation_end"], "observation_end")

    if start > end:
        raise ManifestError("observation_start must not be after observation_end")
    if end > landmark:
        raise ManifestError("observation_end must not be after landmark_time")

    outcome = record["outcome"]
    if outcome not in (0, 1):
        raise ManifestError("outcome must be integer 0 or 1")

    # A negative label is only defensible when outcome ascertainment covers
    # the complete prediction horizon. The default study horizon is 24 hours.
    observable_until = parse_timestamp(
        record["outcome_observable_until"], "outcome_observable_until"
    )
    horizon_end = landmark + __import__("datetime").timedelta(hours=24)
    if observable_until < landmark:
        raise ManifestError("outcome_observable_until cannot precede landmark_time")

    event_time_value = record.get("event_time")
    if outcome == 1 and event_time_value is None:
        raise ManifestError("event_time is required when outcome is 1")
    if outcome == 0 and event_time_value is not None:
        raise ManifestError("event_time must be null when outcome is 0")

    if event_time_value is not None:
        event_time = parse_timestamp(event_time_value, "event_time")
        if event_time <= landmark:
            raise ManifestError("event_time must be after landmark_time")
        if event_time > horizon_end:
            raise ManifestError("event_time falls outside the 24-hour prediction horizon")
        if observable_until < event_time:
            raise ManifestError("outcome_observable_until precedes event_time")
    elif observable_until < horizon_end:
        raise ManifestError(
            "negative outcome requires complete 24-hour outcome ascertainment"
        )

    modalities = record["modalities"]
    if not isinstance(modalities, dict):
        raise ManifestError("modalities must be an object")
    absent_keys = [m for m in MODALITIES if m not in modalities]
    if absent_keys:
        raise ManifestError(f"Missing modality keys: {', '.join(absent_keys)}")

    issues: list[str] = []
    for modality in MODALITIES:
        payload = modalities[modality]
        if not isinstance(payload, dict):
            raise ManifestError(f"modalities.{modality} must be an object")
        observations = payload.get("observations", [])
        if not isinstance(observations, list):
            raise ManifestError(f"modalities.{modality}.observations must be a list")

        for index, observation in enumerate(observations):
            if not isinstance(observation, dict):
                raise ManifestError(f"{modality} observation {index} must be an object")
            timestamp = parse_timestamp(
                observation.get("timestamp"),
                f"modalities.{modality}.observations[{index}].timestamp",
            )
            if "quality" in observation:
                quality = observation["quality"]
                if not isinstance(quality, (int, float)) or not 0 <= quality <= 1:
                    raise ManifestError(
                        f"{modality} observation {index} quality must be between 0 and 1"
                    )
            if timestamp > landmark:
                issues.append(f"{modality}:post_landmark_observation")
            elif timestamp < start or timestamp > end:
                issues.append(f"{modality}:outside_observation_window")

    return issues
