import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from unihealth.temporal import UniHealthTemporalTransformer


def main():
    torch.manual_seed(42)

    model = UniHealthTemporalTransformer(
        embedding_dim=512,
        num_heads=8,
        num_layers=2,
        feedforward_dim=1024,
        dropout=0.1,
    )

    model.eval()

    batch_size = 4
    sequence_length = 7
    embedding_dim = 512

    embeddings = torch.randn(
        batch_size, sequence_length, embedding_dim
    )

    # Elapsed hours from each patient's first landmark.
    time_hours = torch.tensor([
        [0, 6, 12, 18, 24, 30, 36],
        [0, 6, 12, 18, 24, 30, 0],
        [0, 6, 12, 18, 24, 0, 0],
        [0, 6, 12, 0, 0, 0, 0],
    ], dtype=torch.float32)

    # True indicates padding.
    padding_mask = torch.tensor([
        [False, False, False, False, False, False, False],
        [False, False, False, False, False, False, True],
        [False, False, False, False, False, True, True],
        [False, False, False, True, True, True, True],
    ])

    with torch.no_grad():
        output = model(
            shared_embeddings=embeddings,
            time_hours=time_hours,
            padding_mask=padding_mask,
        )

    temporal = output["temporal_embeddings"]
    logits = output["logits"]

    assert temporal.shape == (4, 7, 512)
    assert logits.shape == (4, 7)
    assert torch.isfinite(temporal).all()
    assert torch.isfinite(logits).all()

    # Verify that changing future inputs cannot alter earlier predictions.
    modified_embeddings = embeddings.clone()
    modified_embeddings[:, 4:, :] += 10.0

    with torch.no_grad():
        modified_output = model(
            shared_embeddings=modified_embeddings,
            time_hours=time_hours,
            padding_mask=padding_mask,
        )

    causal_difference = (
        output["logits"][:, :4]
        - modified_output["logits"][:, :4]
    ).abs().max().item()

    assert causal_difference < 1e-5, (
        f"Causal masking failed. Maximum difference: {causal_difference}"
    )

    print("Temporal Transformer smoke test passed.")
    print("Temporal embeddings:", tuple(temporal.shape))
    print("Prediction logits:", tuple(logits.shape))
    print("Causal masking: verified")
    print("Finite outputs: verified")


if __name__ == "__main__":
    main()
