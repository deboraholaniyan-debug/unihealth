import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from unihealth.end_to_end import UniHealthEndToEnd


def main():
    torch.manual_seed(42)

    batch_size = 4
    sequence_length = 7

    clinical_dim = 207
    physiological_dim = 51
    quality_dim = 3
    embedding_dim = 512

    model = UniHealthEndToEnd(
        clinical_input_dim=clinical_dim,
        physiological_input_dim=physiological_dim,
        embedding_dim=embedding_dim,
    )

    model.eval()

    clinical_x = torch.randn(
        batch_size, sequence_length, clinical_dim
    )

    physiological_x = torch.randn(
        batch_size, sequence_length, physiological_dim
    )

    clinical_quality = torch.rand(
        batch_size, sequence_length, quality_dim
    )

    physiological_quality = torch.rand(
        batch_size, sequence_length, quality_dim
    )

    clinical_available = torch.ones(
        batch_size, sequence_length, dtype=torch.bool
    )

    physiological_available = torch.ones(
        batch_size, sequence_length, dtype=torch.bool
    )

    padding_mask = torch.tensor([
        [False, False, False, False, False, False, False],
        [False, False, False, False, False, False, True],
        [False, False, False, False, False, True, True],
        [False, False, False, True, True, True, True],
    ])

    time_hours = torch.tensor([
        [0, 6, 12, 18, 24, 30, 36],
        [0, 6, 12, 18, 24, 30, 0],
        [0, 6, 12, 18, 24, 0, 0],
        [0, 6, 12, 0, 0, 0, 0],
    ], dtype=torch.float32)

    with torch.no_grad():
        output = model(
            clinical_x=clinical_x,
            physiological_x=physiological_x,
            clinical_quality=clinical_quality,
            physiological_quality=physiological_quality,
            clinical_available=clinical_available,
            physiological_available=physiological_available,
            time_hours=time_hours,
            padding_mask=padding_mask,
        )

    expected_sequence_shape = (
        batch_size, sequence_length, embedding_dim
    )

    for key in [
        "clinical_embedding",
        "physiological_embedding",
        "shared_embedding",
        "temporal_embeddings",
    ]:
        assert output[key].shape == expected_sequence_shape
        assert torch.isfinite(output[key]).all()

    assert output["logits"].shape == (
        batch_size, sequence_length
    )

    assert output["fusion_weights"].shape == (
        batch_size, sequence_length, 2
    )

    assert torch.isfinite(output["logits"]).all()

    # Verify that shared embeddings remain L2-normalised.
    norms = torch.linalg.vector_norm(
        output["shared_embedding"], dim=-1
    )

    valid_norms = norms[~padding_mask]

    assert torch.allclose(
        valid_norms,
        torch.ones_like(valid_norms),
        atol=1e-4,
    )

    # Verify that the model supports gradient propagation.
    model.train()

    output = model(
        clinical_x=clinical_x,
        physiological_x=physiological_x,
        clinical_quality=clinical_quality,
        physiological_quality=physiological_quality,
        clinical_available=clinical_available,
        physiological_available=physiological_available,
        time_hours=time_hours,
        padding_mask=padding_mask,
    )

    valid_logits = output["logits"][~padding_mask]
    loss = valid_logits.square().mean()
    loss.backward()

    clinical_gradients = [
    parameter.grad
    for parameter in model.representation.clinical_encoder.parameters()
    if parameter.requires_grad
    ]

    assert any(
    gradient is not None and torch.isfinite(gradient).all()
    for gradient in clinical_gradients
), "Clinical encoder did not receive gradients."

    print("UniHealth end-to-end integration test passed.")
    print("Clinical embeddings:", tuple(output["clinical_embedding"].shape))
    print("Physiological embeddings:", tuple(output["physiological_embedding"].shape))
    print("Shared embeddings:", tuple(output["shared_embedding"].shape))
    print("Temporal embeddings:", tuple(output["temporal_embeddings"].shape))
    print("Fusion weights:", tuple(output["fusion_weights"].shape))
    print("Prediction logits:", tuple(output["logits"].shape))
    print("Embedding normalisation: verified")
    print("Gradient propagation: verified")


if __name__ == "__main__":
    main()
