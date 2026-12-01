
from pathlib import Path
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly


# ============================================================
# PATH CONFIGURATION
# ============================================================

INPUT_MANIFEST = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio"
    r"\icbhi\icbhi_cycle_manifest_split.csv"
)

OUTPUT_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio"
    r"\icbhi\processed_16khz"
)

SEGMENT_DIR = OUTPUT_ROOT / "segments"

OUTPUT_MANIFEST = (
    OUTPUT_ROOT / "icbhi_16khz_manifest.csv"
)

AUDIT_FILE = (
    OUTPUT_ROOT / "preprocessing_audit.csv"
)

TARGET_SAMPLE_RATE = 16000

VALID_SPLITS = {"train", "validation", "test"}


# ============================================================
# AUDIO RESAMPLING
# ============================================================

def resample_audio(audio, original_rate, target_rate):
    """
    Resample an audio waveform to the target sample rate
    using polyphase filtering.
    """

    if original_rate == target_rate:
        return audio.astype(np.float32)

    divisor = gcd(original_rate, target_rate)

    up = target_rate // divisor
    down = original_rate // divisor

    resampled = resample_poly(
        audio,
        up,
        down
    )

    return resampled.astype(np.float32)


# ============================================================
# MAIN PREPROCESSING PIPELINE
# ============================================================

def main():

    SEGMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not INPUT_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Input manifest not found: {INPUT_MANIFEST}"
        )

    df = pd.read_csv(
        INPUT_MANIFEST,
        low_memory=False
    )

    # --------------------------------------------------------
    # 1. Validate manifest schema
    # --------------------------------------------------------

    required = {
        "cycle_id",
        "recording_id",
        "patient_id",
        "start_seconds",
        "end_seconds",
        "cycle_label",
        "cycle_label_name",
        "audio_path",
        "split",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["cycle_id"].duplicated().any():
        raise ValueError(
            "Duplicate cycle IDs found."
        )

    if df["patient_id"].isna().any():
        raise ValueError(
            "Missing patient IDs detected."
        )

    if not set(df["split"].dropna().unique()).issubset(
        VALID_SPLITS
    ):
        raise ValueError(
            "Unexpected split label detected."
        )

    if df["split"].isna().any():
        raise ValueError(
            "Missing split assignments detected."
        )

    records = []
    audit = []

    # --------------------------------------------------------
    # 2. Process each respiratory cycle
    # --------------------------------------------------------

    total_cycles = len(df)

    print("=" * 65)
    print("UNIHealth ICBHI AUDIO PREPROCESSING")
    print("=" * 65)

    print("Input cycles:", total_cycles)
    print("Target sample rate:", TARGET_SAMPLE_RATE)
    print("Output directory:", SEGMENT_DIR)

    for index, row in df.iterrows():

        cycle_id = str(row["cycle_id"])

        source_path = Path(
            str(row["audio_path"])
        )

        try:

            # -----------------------------------------------
            # Validate source recording
            # -----------------------------------------------

            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Audio file not found: {source_path}"
                )

            start = float(row["start_seconds"])
            end = float(row["end_seconds"])

            if not np.isfinite(start) or not np.isfinite(end):
                raise ValueError(
                    "Non-finite annotation time."
                )

            if start < 0 or end <= start:
                raise ValueError(
                    "Invalid cycle boundaries."
                )

            # -----------------------------------------------
            # Read original audio
            # -----------------------------------------------

            audio, source_rate = sf.read(
                source_path,
                dtype="float32",
                always_2d=False
            )

            if audio.ndim != 1:
                raise ValueError(
                    f"Expected mono audio; received shape {audio.shape}"
                )

            if not np.isfinite(audio).all():
                raise ValueError(
                    "Audio contains non-finite values."
                )

            if source_rate <= 0:
                raise ValueError(
                    "Invalid source sample rate."
                )

            # -----------------------------------------------
            # Convert annotation times to sample indices
            # -----------------------------------------------

            start_sample = int(
                round(start * source_rate)
            )

            end_sample = int(
                round(end * source_rate)
            )

            if (
                start_sample < 0
                or start_sample >= len(audio)
                or end_sample > len(audio)
            ):
                raise ValueError(
                    "Cycle boundaries exceed recording duration."
                )

            # -----------------------------------------------
            # Extract respiratory cycle
            # -----------------------------------------------

            segment = audio[
                start_sample:end_sample
            ]

            if len(segment) == 0:
                raise ValueError(
                    "Empty respiratory-cycle segment."
                )

            # -----------------------------------------------
            # Resample to 16 kHz
            # -----------------------------------------------

            resampled = resample_audio(
                segment,
                source_rate,
                TARGET_SAMPLE_RATE
            )

            if len(resampled) == 0:
                raise ValueError(
                    "Empty resampled waveform."
                )

            if not np.isfinite(resampled).all():
                raise ValueError(
                    "Resampled audio contains non-finite values."
                )

            # -----------------------------------------------
            # Save processed segment
            # -----------------------------------------------

            output_path = (
                SEGMENT_DIR / f"{cycle_id}.wav"
            )

            sf.write(
                output_path,
                resampled,
                TARGET_SAMPLE_RATE,
                subtype="PCM_16"
            )

            # -----------------------------------------------
            # Verify saved waveform
            # -----------------------------------------------

            saved_info = sf.info(output_path)

            if saved_info.samplerate != TARGET_SAMPLE_RATE:
                raise ValueError(
                    "Saved waveform has an incorrect sample rate."
                )

            if saved_info.channels != 1:
                raise ValueError(
                    "Saved waveform is not mono."
                )

            # -----------------------------------------------
            # Record processed metadata
            # -----------------------------------------------

            records.append({
                "cycle_id": cycle_id,
                "recording_id": row["recording_id"],
                "patient_id": row["patient_id"],
                "split": row["split"],
                "cycle_label": int(row["cycle_label"]),
                "cycle_label_name": row["cycle_label_name"],
                "diagnosis": row.get("diagnosis", None),
                "start_seconds": start,
                "end_seconds": end,
                "duration_seconds": (
                    len(resampled) / TARGET_SAMPLE_RATE
                ),
                "source_sample_rate": source_rate,
                "target_sample_rate": TARGET_SAMPLE_RATE,
                "num_samples": len(resampled),
                "audio_path": str(output_path),
            })

            audit.append({
                "cycle_id": cycle_id,
                "status": "success",
                "reason": "",
            })

        except Exception as exc:

            audit.append({
                "cycle_id": cycle_id,
                "status": "failed",
                "reason": str(exc),
            })

        # -----------------------------------------------
        # Progress reporting
        # -----------------------------------------------

        if (index + 1) % 500 == 0:
            print(
                f"Processed {index + 1}/{total_cycles} cycles"
            )

    # ========================================================
    # 3. SAVE OUTPUTS
    # ========================================================

    output_df = pd.DataFrame(records)

    audit_df = pd.DataFrame(audit)

    output_df.to_csv(
        OUTPUT_MANIFEST,
        index=False
    )

    audit_df.to_csv(
        AUDIT_FILE,
        index=False
    )

    # ========================================================
    # 4. PREPROCESSING SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("ICBHI 16 kHz AUDIO PREPROCESSING SUMMARY")
    print("=" * 65)

    print("Input cycles:", len(df))
    print("Successfully processed:", len(output_df))

    failed_count = (
        audit_df["status"] == "failed"
    ).sum()

    print("Failed:", failed_count)

    if not output_df.empty:

        print("\nRespiratory-cycle distribution:")

        print(
            output_df["cycle_label_name"]
            .value_counts()
            .to_string()
        )

        print("\nSplit distribution:")

        print(
            output_df.groupby("split").agg(
                cycles=("cycle_id", "count"),
                patients=("patient_id", "nunique"),
                recordings=("recording_id", "nunique"),
            ).to_string()
        )

        print("\nTarget sample-rate distribution:")

        print(
            output_df["target_sample_rate"]
            .value_counts()
            .to_string()
        )

        print("\nSource sample-rate distribution:")

        print(
            output_df["source_sample_rate"]
            .value_counts()
            .to_string()
        )

        print("\nDuration statistics:")

        print(
            output_df["duration_seconds"]
            .describe()
            .round(3)
            .to_string()
        )

        # -----------------------------------------------
        # Verify patient-level separation
        # -----------------------------------------------

        splits = {
            name: set(
                output_df.loc[
                    output_df["split"] == name,
                    "patient_id"
                ].astype(str)
            )
            for name in ["train", "validation", "test"]
        }

        print("\nPatient overlap:")

        print(
            "Train-validation:",
            len(
                splits["train"] & splits["validation"]
            )
        )

        print(
            "Train-test:",
            len(
                splits["train"] & splits["test"]
            )
        )

        print(
            "Validation-test:",
            len(
                splits["validation"] & splits["test"]
            )
        )

        assert not (
            splits["train"] & splits["validation"]
        )

        assert not (
            splits["train"] & splits["test"]
        )

        assert not (
            splits["validation"] & splits["test"]
        )

    # ========================================================
    # 5. FINAL INTEGRITY CHECK
    # ========================================================

    print("\nOutput manifest:", OUTPUT_MANIFEST)
    print("Audit file:", AUDIT_FILE)
    print("Audio segments:", SEGMENT_DIR)

    if failed_count > 0 or len(output_df) != len(df):

        raise RuntimeError(
            "Preprocessing incomplete. "
            "Inspect preprocessing_audit.csv for failed cycles."
        )

    if output_df["cycle_id"].nunique() != len(df):

        raise RuntimeError(
            "Processed cycle IDs do not match input cycle IDs."
        )

    print("\nAll integrity checks passed.")
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
