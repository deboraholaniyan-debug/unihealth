
from pathlib import Path
from zipfile import ZipFile
from collections import Counter, defaultdict
import re
import pandas as pd
from io import BytesIO

ZIP_PATH = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (4).zip"
)

def is_recording_file(name, extension):
    return name.lower().endswith(extension)

def main():
    with ZipFile(ZIP_PATH, "r") as z:
        names = [
            n for n in z.namelist()
            if not n.endswith("/")
        ]

        wavs = [
            n for n in names if is_recording_file(n, ".wav")
        ]
        txts = [
            n for n in names if is_recording_file(n, ".txt")
        ]

        # Compare recording stems without regard to directory or case.
        wav_by_stem = defaultdict(list)
        txt_by_stem = defaultdict(list)

        for name in wavs:
            wav_by_stem[Path(name).stem.lower()].append(name)

        for name in txts:
            txt_by_stem[Path(name).stem.lower()].append(name)

        print("=" * 65)
        print("1. DUPLICATE RECORDING AUDIT")
        print("=" * 65)

        print("WAV entries:", len(wavs))
        print("Unique WAV stems:", len(wav_by_stem))
        print("TXT entries:", len(txts))
        print("Unique TXT stems:", len(txt_by_stem))

        duplicate_wavs = {
            stem: paths for stem, paths in wav_by_stem.items()
            if len(paths) > 1
        }

        duplicate_txts = {
            stem: paths for stem, paths in txt_by_stem.items()
            if len(paths) > 1
        }

        print("WAV stems with multiple paths:", len(duplicate_wavs))
        print("TXT stems with multiple paths:", len(duplicate_txts))

        print("\nExamples of duplicate WAV paths:")
        for stem, paths in list(duplicate_wavs.items())[:5]:
            print(stem)
            for path in paths:
                print(" ", path)

        matched = set(wav_by_stem) & set(txt_by_stem)
        print("\nUnique matched recording stems:", len(matched))
        print("WAV-only stems:", len(set(wav_by_stem) - set(txt_by_stem)))
        print("TXT-only stems:", len(set(txt_by_stem) - set(wav_by_stem)))

        print("\n" + "=" * 65)
        print("2. ANNOTATION VALIDITY AUDIT")
        print("=" * 65)

        invalid_reasons = Counter()
        invalid_examples = []
        label_counts = Counter()
        total_rows = 0

        for name in txts:
            # Ignore non-recording documentation files.
            stem = Path(name).stem.lower()
            if stem not in wav_by_stem:
                continue

            content = z.read(name).decode(
                "utf-8", errors="replace"
            )

            for line_no, line in enumerate(content.splitlines(), 1):
                line = line.strip()
                if not line:
                    continue

                total_rows += 1
                parts = re.split(r"\s+", line)

                reason = None

                if len(parts) != 4:
                    reason = "incorrect_field_count"
                else:
                    try:
                        start = float(parts[0])
                        end = float(parts[1])
                        crackles = int(parts[2])
                        wheezes = int(parts[3])

                        if start < 0:
                            reason = "negative_start"
                        elif end <= start:
                            reason = "invalid_interval"
                        elif crackles not in (0, 1):
                            reason = "invalid_crackles_label"
                        elif wheezes not in (0, 1):
                            reason = "invalid_wheezes_label"
                        else:
                            label_counts[(crackles, wheezes)] += 1

                    except ValueError:
                        reason = "non_numeric_or_non_integer_field"

                if reason:
                    invalid_reasons[reason] += 1

                    if len(invalid_examples) < 20:
                        invalid_examples.append(
                            (name, line_no, reason, line)
                        )

        print("Annotation rows examined:", total_rows)
        print("Invalid rows:", sum(invalid_reasons.values()))

        print("\nInvalidity reasons:")
        for reason, count in invalid_reasons.most_common():
            print(f"{reason}: {count}")

        print("\nValid cycle labels:")
        for label, count in sorted(label_counts.items()):
            print(
                f"Crackles={label[0]}, "
                f"Wheezes={label[1]}: {count}"
            )

        print("\nExamples of flagged rows:")
        for item in invalid_examples:
            print(item)

        print("\n" + "=" * 65)
        print("3. PATIENT DIAGNOSIS AUDIT")
        print("=" * 65)

        diagnosis_files = [
            n for n in names
            if Path(n).name.lower() == "patient_diagnosis.csv"
        ]

        for name in diagnosis_files:
            print("\nDiagnosis file:", name)

            df = pd.read_csv(
                BytesIO(z.read(name)),
                low_memory=False
            )

            print("Shape:", df.shape)
            print("Columns:", df.columns.tolist())
            print(df.head(10).to_string(index=False))

            print("\nMissing values:")
            print(df.isna().sum().to_string())

            print("\nPotential diagnosis distribution:")
            for col in df.columns:
                if df[col].dtype == "object":
                    print(f"\n{col}:")
                    print(df[col].value_counts(dropna=False).head(30))

        print("\n" + "=" * 65)
        print("4. PARTICIPANT COUNT")
        print("=" * 65)

        participant_ids = set()
        for stem in matched:
            # ICBHI recording names begin with the participant number.
            participant = stem.split("_")[0]
            if participant.isdigit():
                participant_ids.add(participant)

        print("Participants represented in matched recordings:",
              len(participant_ids))
        print("Participant IDs:", sorted(participant_ids, key=int))

        print("\nDETAILED AUDIT COMPLETE")


if __name__ == "__main__":
    main()
