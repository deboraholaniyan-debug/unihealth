import torch
from pathlib import Path

checkpoint_path = Path("models/unihealth_contrastive.pt")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

print("Checkpoint keys:")
print(list(checkpoint.keys()))

print("\nModel parameter names:")
for name, tensor in checkpoint["model_state_dict"].items():
    print(name, tuple(tensor.shape))
