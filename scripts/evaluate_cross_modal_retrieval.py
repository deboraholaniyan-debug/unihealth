import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import GroupShuffleSplit
from unihealth.representation import UniHealthEncoder


SEED = 42
EMBEDDING_DIM = 512
DEVICE = torch.device("cpu")

DATA_PATH = PROJECT_ROOT / "data/processed/landmark_feature_matrix.csv"
MODEL_DIR = PROJECT_ROOT / "models"


def retrieval_metrics(query_embeddings, candidate_embeddings):
    similarity = query_embeddings @ candidate_embeddings.T

    ranks = []
    for i in range(len(similarity)):
        order = np.argsort(-similarity[i])
        rank = int(np.where(order == i)[0][0]) + 1
        ranks.append(rank)

    ranks = np.asarray(ranks)

    return {
        "Recall@1": np.mean(ranks <= 1),
        "Recall@5": np.mean(ranks <= 5),
        "Recall@10": np.mean(ranks <= 10),
        "MRR": np.mean(1.0 / ranks),
        "Median rank": np.median(ranks),
    }


def evaluate_directions(clinical_z, physiological_z):
    return {
        "Clinical-to-physiological": retrieval_metrics(
            clinical_z, physiological_z
        ),
        "Physiological-to-clinical": retrieval_metrics(
            physiological_z, clinical_z
        ),
    }


def extract_embeddings(model, data, paired):
    model.eval()

    with torch.no_grad():
        output = model(
            clinical_x=torch.from_numpy(data["clinical_x"][paired]),
            physiological_x=torch.from_numpy(data["physiological_x"][paired]),
            clinical_quality=torch.from_numpy(data["clinical_quality"][paired]),
            physiological_quality=torch.from_numpy(data["physiological_quality"][paired]),
            clinical_available=torch.from_numpy(data["clinical_available"][paired]),
            physiological_available=torch.from_numpy(data["physiological_available"][paired]),
        )

    return (
        output["clinical_embedding"].cpu().numpy(),
        output["physiological_embedding"].cpu().numpy(),
    )


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("Loading validation data...")

    df = pd.read_csv(DATA_PATH, low_memory=False)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEED,
    )

    _, val_idx = next(
        splitter.split(df, groups=df["uniquepid"])
    )

    val_df = df.iloc[val_idx].copy()

    val_eval_df = (
        val_df.sort_values(["uniquepid", "landmark_offset"])
        .drop_duplicates("uniquepid", keep="first")
        .copy()
    )

    builder = joblib.load(
        MODEL_DIR / "unihealth_preprocessor.joblib"
    )

    data = builder.transform(val_eval_df)

    paired = (
        data["clinical_available"]
        & data["physiological_available"]
    )

    paired_patients = val_eval_df.loc[paired, "uniquepid"]

    if paired_patients.duplicated().any():
        raise ValueError("Validation contains repeated patients.")

    n = int(paired.sum())

    if n < 2:
        raise ValueError("Insufficient paired validation observations.")

    print("Validation patients:", len(val_eval_df))
    print("Paired observations:", n)

    dimensions = builder.dimensions()

    # Randomly initialised reference model
    torch.manual_seed(SEED)

    random_model = UniHealthEncoder(
        clinical_input_dim=dimensions["clinical_input_dim"],
        physiological_input_dim=dimensions["physiological_input_dim"],
        embedding_dim=EMBEDDING_DIM,
    ).to(DEVICE)

    random_clinical, random_physiological = extract_embeddings(
        random_model, data, paired
    )

    random_results = evaluate_directions(
        random_clinical, random_physiological
    )

    # Trained model
    checkpoint = torch.load(
        MODEL_DIR / "unihealth_contrastive.pt",
        map_location=DEVICE,
        weights_only=False,
    )

    trained_model = UniHealthEncoder(
        clinical_input_dim=checkpoint["clinical_input_dim"],
        physiological_input_dim=checkpoint["physiological_input_dim"],
        embedding_dim=checkpoint["embedding_dim"],
    ).to(DEVICE)

    trained_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    trained_clinical, trained_physiological = extract_embeddings(
        trained_model, data, paired
    )

    trained_results = evaluate_directions(
        trained_clinical, trained_physiological
    )

    rows = []

    for direction in random_results:
        for metric in random_results[direction]:
            rows.append({
                "Direction": direction,
                "Metric": metric,
                "Random": random_results[direction][metric],
                "Trained": trained_results[direction][metric],
            })

    results = pd.DataFrame(rows)

    print("\nCross-modal retrieval results")
    print("--------------------------------")

    print(
        results.to_string(
            index=False,
            formatters={
                "Random": "{:.4f}".format,
                "Trained": "{:.4f}".format,
            },
        )
    )

    output_path = MODEL_DIR / "cross_modal_retrieval_results.csv"
    results.to_csv(output_path, index=False)

    print("\nResults saved:", output_path)
    print("Cross-modal retrieval evaluation completed.")


if __name__ == "__main__":
    main()
