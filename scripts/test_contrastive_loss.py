import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit

from unihealth.representation import UniHealthEncoder
from unihealth.representation_data import UniHealthFeatureBuilder
from unihealth.contrastive import patient_aware_contrastive_loss


torch.manual_seed(42)

df = pd.read_csv(
    "data/processed/landmark_feature_matrix.csv",
    low_memory=False,
)

# Patient-disjoint training partition
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, _ = next(
    splitter.split(df, groups=df["uniquepid"])
)

train_df = df.iloc[train_idx].copy()

builder = UniHealthFeatureBuilder()
builder.fit(train_df)

data = builder.transform(train_df)
dimensions = builder.dimensions()

# Contrastive alignment requires both modalities.
paired = (
    data["clinical_available"]
    & data["physiological_available"]
)

patient_codes = pd.factorize(
    train_df.loc[paired, "uniquepid"]
)[0]

dataset = TensorDataset(
    torch.from_numpy(data["clinical_x"][paired]),
    torch.from_numpy(data["physiological_x"][paired]),
    torch.from_numpy(data["clinical_quality"][paired]),
    torch.from_numpy(data["physiological_quality"][paired]),
    torch.from_numpy(data["clinical_available"][paired]),
    torch.from_numpy(data["physiological_available"][paired]),
    torch.tensor(patient_codes, dtype=torch.long),
)

loader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=True,
    drop_last=True,
)

model = UniHealthEncoder(
    clinical_input_dim=dimensions["clinical_input_dim"],
    physiological_input_dim=dimensions["physiological_input_dim"],
    embedding_dim=512,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4,
)

# Test one actual training batch
batch = next(iter(loader))

(
    clinical_x,
    physiological_x,
    clinical_quality,
    physiological_quality,
    clinical_available,
    physiological_available,
    patient_ids,
) = batch

model.train()

optimizer.zero_grad()

output = model(
    clinical_x=clinical_x,
    physiological_x=physiological_x,
    clinical_quality=clinical_quality,
    physiological_quality=physiological_quality,
    clinical_available=clinical_available,
    physiological_available=physiological_available,
)

loss = patient_aware_contrastive_loss(
    output["clinical_embedding"],
    output["physiological_embedding"],
    patient_ids,
)

loss.backward()

clinical_grad = model.clinical_encoder.encoder[0].weight.grad
physiological_grad = model.physiological_encoder.encoder[0].weight.grad

assert torch.isfinite(loss)
assert clinical_grad is not None
assert physiological_grad is not None
assert clinical_grad.norm().item() > 0
assert physiological_grad.norm().item() > 0

optimizer.step()

print("Patient-aware contrastive test")
print("--------------------------------")
print("Paired training observations:", len(dataset))
print("Batch size:", len(patient_ids))
print("Distinct patients in batch:", patient_ids.unique().numel())
print("Same-patient pairs excluded:", int(
    (patient_ids[:, None] == patient_ids[None, :]).sum()
    - len(patient_ids)
))
print("Contrastive loss:", loss.item())
print("Clinical encoder gradient:", clinical_grad.norm().item())
print("Physiological encoder gradient:", physiological_grad.norm().item())
print("Contrastive learning test: PASSED")
