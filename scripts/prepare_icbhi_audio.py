
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import re

import pandas as pd
import soundfile as sf


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ZIP_PATH = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (4).zip"
)

DIAGNOSIS_PATH = Path(
    r"C:\Users\USER\Documents\UniHealth_Data"
    r"\audio\icbhi_patient_diagnosis.csv"
)

OUTPUT_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio\icbhi"
)

AUDIO_DIR = OUTPUT_ROOT / "recordings"
CYCLE_MANIFEST = OUTPUT_ROOT / "icbhi_cycle_manifest.csv"
RECORDING_MANIFEST = OUTPUT_ROOT / "icbhi_recording_manifest.csv"
AUDIT_FILE = OUTPUT_ROOT / "icbhi_extraction_audit.csv"

CANONICAL_PREFIX = (
    "Respiratory_Sound_Database/"
    "Respiratory_Sound_Database/audio_and_txt_files/"
)

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def get_patient_id(recording_id):
    return recording_id.split("_")[0]


def parse_annotation(content, recording_id):
    """
    Parse ICBHI respiratory-cycle annotations.

    Format:
    start_time end_time crackles wheezes
    """

    rows = []

    for line_number, line in enumerate(content.splitlines(), 1):
        line = line.strip()

        if not line:
            continue

        parts = re.split(r"\s+", line)

        if len(parts) != 4:
            raise ValueError(
                f"Unexpected annotation format: "
                f"{recording_id}, line {line_number}: {line}"
            )

        start = float(parts[0])
        end = float(parts[1])
        crackles = int(parts[2])
        wheezes = int(parts[3])

        if start < 0 or end <= start:
            raise ValueError(
                f"Invalid time interval: {recording_id}, "
                f"line {line_number}"
            )

        if crackles not in (0, 1) or wheezes not in (0, 1):
            raise ValueError(
                f"Invalid respiratory labels: {recording_id}, "
                f"line {line_number}"
            )

        if crackles == 0 and wheezes == 0:
            label = 0
            label_name = "normal"
        elif crackles == 0 and wheezes == 1:
            label = 1
            label_name = "wheeze_only"
        elif crackles == 1 and wheezes == 0:
            label = 2
            label_name = "crackles_only"
        else:
            label = 3
            label_name = "crackles_and_wheezes"

        rows.append({
            "recording_id": recording_id,
            "patient_id": get_patient_id(recording_id),
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": end - start,
            "crackles": crackles,
            "wheezes": wheezes,
            "cycle_label": label,
            "cycle_label_name": label_name,
        })

    return rows


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        raise FileNotFoundError(ZIP_PATH)

    if not DIAGNOSIS_PATH.exists():
        raise FileNotFoundError(DIAGNOSIS_PATH)

    diagnosis = pd.read_csv(
        DIAGNOSIS_PATH,
        dtype={"patient_id": str}
    )

    diagnosis["patient_id"] = (
        diagnosis["patient_id"].astype(str).str.strip()
    )

    diagnosis["diagnosis"] = (
        diagnosis["diagnosis"].astype(str).str.strip()
    )

    diagnosis_map = dict(
        zip(diagnosis["patient_id"], diagnosis["diagnosis"])
    )

    cycle_rows = []
    recording_rows = []
    audit_rows = []

    with ZipFile(ZIP_PATH, "r") as archive:

        names = archive.namelist()

        # Select only one canonical copy of each recording.
        wav_map = {}
        txt_map = {}

        for name in names:

            if not name.startswith(CANONICAL_PREFIX):
                continue

            lower_name = name.lower()

            if lower_name.endswith(".wav"):
                stem = Path(name).stem
                wav_map[stem] = name

            elif lower_name.endswith(".txt"):
                stem = Path(name).stem
                txt_map[stem] = name

        recording_ids = sorted(
            set(wav_map).intersection(txt_map)
        )

        print("Unique matched recordings:", len(recording_ids))

        if not recording_ids:
            raise RuntimeError(
                "No matched recordings found. Check archive paths."
            )

        for index, recording_id in enumerate(recording_ids, 1):

            wav_member = wav_map[recording_id]
            txt_member = txt_map[recording_id]

            patient_id = get_patient_id(recording_id)

            if patient_id not in diagnosis_map:
                raise ValueError(
                    f"No diagnosis found for patient {patient_id}"
                )

            output_wav = AUDIO_DIR / f"{recording_id}.wav"

            # Extract each unique recording once.
            if not output_wav.exists():
                output_wav.write_bytes(
                    archive.read(wav_member)
                )

            # Inspect audio properties.
            info = sf.info(str(output_wav))

            if info.frames <= 0 or info.samplerate <= 0:
                raise ValueError(
                    f"Invalid audio file: {recording_id}"
                )

            duration = info.duration

            # Read and parse respiratory-cycle annotations.
            annotation_text = archive.read(
                txt_member
            ).decode("utf-8", errors="replace")

            annotations = parse_annotation(
                annotation_text,
                recording_id
            )

            accepted = 0
            rejected = 0

            for row in annotations:

                # Allow a small floating-point tolerance.
                if row["end_seconds"] > duration + 0.05:
                    rejected += 1
                    continue

                if row["start_seconds"] >= duration:
                    rejected += 1
                    continue

                row["audio_path"] = str(output_wav)
                row["diagnosis"] = diagnosis_map[patient_id]

                cycle_rows.append(row)
                accepted += 1

            recording_rows.append({
                "recording_id": recording_id,
                "patient_id": patient_id,
                "diagnosis": diagnosis_map[patient_id],
                "audio_path": str(output_wav),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "duration_seconds": duration,
                "annotation_cycles": len(annotations),
                "accepted_cycles": accepted,
                "rejected_cycles": rejected,
            })

            audit_rows.append({
                "recording_id": recording_id,
                "patient_id": patient_id,
                "wav_member": wav_member,
                "annotation_member": txt_member,
                "audio_duration_seconds": duration,
                "annotation_cycles": len(annotations),
                "accepted_cycles": accepted,
                "rejected_cycles": rejected,
                "audio_exists": output_wav.exists(),
            })

            if index % 100 == 0:
                print(
                    f"Processed {index}/{len(recording_ids)} "
                    f"recordings"
                )

    # -----------------------------------------------------
    # SAVE MANIFESTS
    # -----------------------------------------------------

    cycles = pd.DataFrame(cycle_rows)
    recordings = pd.DataFrame(recording_rows)
    audit = pd.DataFrame(audit_rows)

    cycles.insert(
        0,
        "cycle_id",
        [
            f"{rid}_cycle_{i:04d}"
            for rid, i in zip(
                cycles["recording_id"],
                cycles.groupby("recording_id").cumcount() + 1
            )
        ]
    )

    cycles.to_csv(CYCLE_MANIFEST, index=False)
    recordings.to_csv(RECORDING_MANIFEST, index=False)
    audit.to_csv(AUDIT_FILE, index=False)

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("ICBHI EXTRACTION SUMMARY")
    print("=" * 65)

    print("Unique recordings:", recordings["recording_id"].nunique())
    print("Unique patients:", recordings["patient_id"].nunique())
    print("Total accepted cycles:", len(cycles))
    print(
        "Rejected cycles:",
        int(recordings["rejected_cycles"].sum())
    )

    print("\nRespiratory-cycle distribution:")
    print(
        cycles["cycle_label_name"]
        .value_counts()
        .to_string()
    )

    print("\nPatient diagnosis distribution:")
    print(
        recordings.drop_duplicates("patient_id")["diagnosis"]
        .value_counts()
        .to_string()
    )

    print("\nSample-rate distribution:")
    print(
        recordings["sample_rate"]
        .value_counts()
        .to_string()
    )

    print("\nChannel distribution:")
    print(
        recordings["channels"]
        .value_counts()
        .to_string()
    )

    print("\nOutput files:")
    print("Audio:", AUDIO_DIR)
    print("Cycle manifest:", CYCLE_MANIFEST)
    print("Recording manifest:", RECORDING_MANIFEST)
    print("Audit:", AUDIT_FILE)

    print("\nExtraction completed.")


if __name__ == "__main__":
    main()
