from pathlib import Path
from io import BytesIO
import re

import soundfile as sf
from datasets import Audio, load_dataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_ID = "szzs1693/coswara-data"

OUTPUT_DIR = Path.home() / "Documents" / "UniHealth_Data" / "audio" / "coswara_pilot"

MAX_PARTICIPANTS = 200

TARGET_AUDIO_TYPES = {
    "breathing-deep",
    "breathing-shallow",
    "cough-heavy",
    "cough-shallow",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load the public training split in streaming mode
# --------------------------------------------------

print("Loading Coswara training split...")

dataset = load_dataset(
    DATASET_ID,
    "audio",
    split="train",
    streaming=True,
)

# Avoid automatic audio decoding. We will read the
# encoded audio bytes using soundfile.
dataset = dataset.cast_column("audio", Audio(decode=False))

print("Starting controlled extraction...")

participants = set()
exported = []
skipped = 0

for example in dataset:

    participant_id = str(example.get("participant_id", "")).strip()
    audio_type = example.get("audio_type")
    quality_score = example.get("quality_score")
    audio_object = example.get("audio")

    if not participant_id or audio_type not in TARGET_AUDIO_TYPES:
        continue

    if quality_score is None or int(quality_score) < 1:
        skipped += 1
        continue

    if audio_object is None:
        skipped += 1
        continue

    # Limit the pilot to 200 distinct participants.
    if participant_id not in participants:
        if len(participants) >= MAX_PARTICIPANTS:
            break
        participants.add(participant_id)

    try:
        audio_bytes = audio_object.get("bytes")
        audio_path = audio_object.get("path")

        if audio_bytes is not None:
            samples, sample_rate = sf.read(
                BytesIO(audio_bytes),
                dtype="float32",
            )
        elif audio_path:
            samples, sample_rate = sf.read(
                audio_path,
                dtype="float32",
            )
        else:
            skipped += 1
            continue

        # Create a filesystem-safe filename.
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", participant_id)
        filename = f"{safe_id}_{audio_type}.wav"
        output_path = OUTPUT_DIR / filename

        sf.write(output_path, samples, sample_rate)

        exported.append({
            "participant_id": participant_id,
            "audio_type": audio_type,
            "quality_score": quality_score,
            "covid_status": example.get("covid_status"),
            "age": example.get("age"),
            "gender": example.get("gender"),
            "country": example.get("country"),
            "filename": filename,
            "sampling_rate": sample_rate,
        })

        if len(exported) % 25 == 0:
            print(
                f"Exported {len(exported)} recordings "
                f"from {len(participants)} participants..."
            )

    except Exception as exc:
        skipped += 1
        print(
            f"Skipped participant {participant_id}, "
            f"type {audio_type}: {exc}"
        )

# --------------------------------------------------
# Save metadata
# --------------------------------------------------

import pandas as pd

metadata_path = OUTPUT_DIR / "coswara_pilot_metadata.csv"

pd.DataFrame(exported).to_csv(metadata_path, index=False)

print("\n========== COSWARA EXTRACTION SUMMARY ==========")
print(f"Participants encountered: {len(participants)}")
print(f"Recordings exported:       {len(exported)}")
print(f"Records skipped:           {skipped}")
print(f"Metadata:                  {metadata_path}")
print(f"Audio directory:           {OUTPUT_DIR}")

if exported:
    print("\nRecordings by audio type:")
    print(
        pd.Series([row["audio_type"] for row in exported])
        .value_counts()
        .to_string()
    )
else:
    print("\nNo recordings were exported. Check the dataset schema and errors.")
