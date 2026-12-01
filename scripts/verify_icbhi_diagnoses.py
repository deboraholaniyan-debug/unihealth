
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import pandas as pd

ZIP_PATH = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (4).zip"
)

DIAGNOSIS_FILE = (
    "Respiratory_Sound_Database/"
    "Respiratory_Sound_Database/patient_diagnosis.csv"
)

def main():
    with ZipFile(ZIP_PATH, "r") as archive:
        raw = archive.read(DIAGNOSIS_FILE)

    diagnosis = pd.read_csv(
        BytesIO(raw),
        header=None,
        names=["patient_id", "diagnosis"],
        dtype={"patient_id": str, "diagnosis": str}
    )

    diagnosis["patient_id"] = diagnosis["patient_id"].str.strip()
    diagnosis["diagnosis"] = diagnosis["diagnosis"].str.strip()

    print("=" * 60)
    print("ICBHI PATIENT DIAGNOSIS VERIFICATION")
    print("=" * 60)

    print("\nShape:", diagnosis.shape)
    print("Unique patients:", diagnosis["patient_id"].nunique())
    print("Missing values:")
    print(diagnosis.isna().sum())

    print("\nDiagnosis distribution:")
    print(
        diagnosis["diagnosis"]
        .value_counts()
        .to_string()
    )

    print("\nPatient ID range:")
    print(
        diagnosis["patient_id"].astype(int).min(),
        "to",
        diagnosis["patient_id"].astype(int).max()
    )

    print("\nDuplicate patient IDs:")
    print(
        diagnosis.loc[
            diagnosis["patient_id"].duplicated(keep=False)
        ].to_string(index=False)
    )

    print("\nAll diagnosis records:")
    print(diagnosis.to_string(index=False))

    output = Path(
        r"C:\Users\USER\Documents\UniHealth_Data"
        r"\audio\icbhi_patient_diagnosis.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    diagnosis.to_csv(output, index=False)

    print("\nCorrected diagnosis file saved to:")
    print(output)

if __name__ == "__main__":
    main()
