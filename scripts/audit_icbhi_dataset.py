
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import re

ZIP_PATH = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (4).zip"
)

EXPECTED_FOLDER = (
    "Respiratory_Sound_Database/"
    "Respiratory_Sound_Database/audio_and_txt_files/"
)

def recording_id(filename):
    return Path(filename).stem

def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset ZIP not found: {ZIP_PATH}")

    with ZipFile(ZIP_PATH, "r") as archive:
        names = [
            name for name in archive.namelist()
            if not name.endswith("/")
        ]

        wav_files = [
            name for name in names
            if name.lower().endswith(".wav")
        ]

        txt_files = [
            name for name in names
            if name.lower().endswith(".txt")
        ]

        other_files = [
            name for name in names
            if not name.lower().endswith((".wav", ".txt"))
        ]

        wav_ids = {recording_id(name) for name in wav_files}
        txt_ids = {recording_id(name) for name in txt_files}

        matched = wav_ids & txt_ids
        missing_annotations = wav_ids - txt_ids
        missing_audio = txt_ids - wav_ids

        print("=" * 65)
        print("ICBHI RESPIRATORY SOUND DATASET AUDIT")
        print("=" * 65)

        print(f"\nZIP file: {ZIP_PATH.name}")
        print(f"Total files: {len(names)}")
        print(f"WAV recordings: {len(wav_files)}")
        print(f"TXT annotations: {len(txt_files)}")
        print(f"Matched WAV/TXT pairs: {len(matched)}")
        print(f"WAV files without annotations: {len(missing_annotations)}")
        print(f"TXT files without WAV recordings: {len(missing_audio)}")

        print("\nOTHER FILES:")
        for name in other_files[:20]:
            print(" ", name)

        if len(other_files) > 20:
            print(f" ... and {len(other_files) - 20} more")

        print("\nEXAMPLE ANNOTATIONS:")
        for name in sorted(txt_files)[:5]:
            content = archive.read(name).decode(
                "utf-8", errors="replace"
            )
            print(f"\n{name}")
            print(content[:1000])

        print("\nANNOTATION STRUCTURE AUDIT:")

        cycle_counts = Counter()
        invalid_lines = []
        total_annotation_rows = 0
        example_rows = []

        for name in txt_files:
            content = archive.read(name).decode(
                "utf-8", errors="replace"
            )

            for line_number, line in enumerate(
                content.splitlines(), start=1
            ):
                line = line.strip()
                if not line:
                    continue

                parts = re.split(r"\s+", line)
                total_annotation_rows += 1

                if len(parts) != 4:
                    invalid_lines.append(
                        (name, line_number, line)
                    )
                    continue

                try:
                    start = float(parts[0])
                    end = float(parts[1])
                    crackles = int(parts[2])
                    wheezes = int(parts[3])

                    if start < 0 or end <= start:
                        invalid_lines.append(
                            (name, line_number, line)
                        )

                    if crackles not in (0, 1):
                        invalid_lines.append(
                            (name, line_number, line)
                        )

                    if wheezes not in (0, 1):
                        invalid_lines.append(
                            (name, line_number, line)
                        )

                    cycle_counts[(crackles, wheezes)] += 1

                    if len(example_rows) < 10:
                        example_rows.append(
                            (name, start, end, crackles, wheezes)
                        )

                except ValueError:
                    invalid_lines.append(
                        (name, line_number, line)
                    )

        print(f"Total annotation rows: {total_annotation_rows}")
        print(f"Invalid annotation rows: {len(invalid_lines)}")

        print("\nRESPIRATORY SOUND LABEL DISTRIBUTION:")
        print("Crackles | Wheezes | Annotation cycles")

        for (crackles, wheezes), count in sorted(
            cycle_counts.items()
        ):
            print(
                f"    {crackles}    |"
                f"    {wheezes}    | {count}"
            )

        print("\nEXAMPLE VALID ANNOTATION ROWS:")
        for row in example_rows:
            print(row)

        print("\nPAIRING EXAMPLES:")
        for item in sorted(matched)[:10]:
            print(" ", item)

        if missing_annotations:
            print("\nWAV FILES WITHOUT TXT:")
            for item in sorted(missing_annotations)[:20]:
                print(" ", item)

        if missing_audio:
            print("\nTXT FILES WITHOUT WAV:")
            for item in sorted(missing_audio)[:20]:
                print(" ", item)

        print("\nAUDIT COMPLETE")

if __name__ == "__main__":
    main()
