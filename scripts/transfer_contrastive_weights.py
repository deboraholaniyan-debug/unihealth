import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from unihealth.end_to_end import UniHealthEndToEnd


def main():
    checkpoint_path = PROJECT_ROOT / "models" / "unihealth_contrastive.pt"
    output_path = PROJECT_ROOT / "models" / "unihealth_end_to_end_initialised.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = UniHealthEndToEnd(
        clinical_input_dim=checkpoint["clinical_input_dim"],
        physiological_input_dim=checkpoint["physiological_input_dim"],
        embedding_dim=checkpoint["embedding_dim"],
    )

    pretrained_state = checkpoint["model_state_dict"]
    current_state = model.state_dict()

    transferred = []

    for source_name, parameter in pretrained_state.items():
        if source_name.startswith("clinical_encoder.") or source_name.startswith("physiological_encoder."):
            target_name = "representation." + source_name

            if target_name not in current_state:
                raise KeyError(f"Missing target parameter: {target_name}")

            if current_state[target_name].shape != parameter.shape:
                raise ValueError(f"Shape mismatch: {target_name}")

            current_state[target_name] = parameter.clone()
            transferred.append((source_name, target_name))

    model.load_state_dict(current_state, strict=True)

    for source_name, target_name in transferred:
        assert torch.equal(
            model.state_dict()[target_name],
            pretrained_state[source_name],
        )

    expected = {
        name for name in current_state
        if name.startswith("representation.clinical_encoder.")
        or name.startswith("representation.physiological_encoder.")
    }

    transferred_targets = {target for _, target in transferred}

    assert expected == transferred_targets, (
        "Not all modality encoder parameters were transferred."
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "clinical_input_dim": checkpoint["clinical_input_dim"],
            "physiological_input_dim": checkpoint["physiological_input_dim"],
            "embedding_dim": checkpoint["embedding_dim"],
            "source_checkpoint": "unihealth_contrastive.pt",
            "transferred_parameters": [source for source, _ in transferred],
        },
        output_path,
    )

    print("Checkpoint transfer completed.")
    print("Transferred parameter tensors:", len(transferred))
    print("Clinical encoder: verified")
    print("Physiological encoder: verified")
    print("Fusion gate: freshly initialised")
    print("Temporal Transformer: freshly initialised")
    print("Prediction head: freshly initialised")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
