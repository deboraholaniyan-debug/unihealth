import torch
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from unihealth.representation import UniHealthEncoder
from unihealth.representation_data import UniHealthFeatureBuilder
from unihealth.representation import UniHealthEncoder
from unihealth.representation_data import UniHealthFeatureBuilder

# Load actual landmark data
df = pd.read_csv(
    "data/processed/landmark_feature_matrix.csv",
    low_memory=False,
)

# Patient-disjoint partition for integration testing only
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["uniquepid"])
)

train_df = df.iloc[train_idx]
test_df = df.iloc[test_idx]

# Fit preprocessing on training partition only
builder = UniHealthFeatureBuilder()
builder.fit(train_df)

train = builder.transform(train_df)
test = builder.transform(test_df)

dimensions = builder.dimensions()

# Instantiate the actual UniHealth architecture
model = UniHealthEncoder(
    clinical_input_dim=dimensions["clinical_input_dim"],
    physiological_input_dim=dimensions["physiological_input_dim"],
    embedding_dim=512,
)

model.eval()

# Forward pass using actual eICU feature values
with torch.no_grad():
    output = model(
        clinical_x=torch.from_numpy(test["clinical_x"]),
        physiological_x=torch.from_numpy(test["physiological_x"]),
        clinical_quality=torch.from_numpy(
            test["clinical_quality"]
        ),
        physiological_quality=torch.from_numpy(
            test["physiological_quality"]
        ),
        clinical_available=torch.from_numpy(
            test["clinical_available"]
        ),
        physiological_available=torch.from_numpy(
            test["physiological_available"]
        ),
    )

print("UniHealth real-data integration")
print("--------------------------------")

for name, tensor in output.items():
    print(f"{name}: {tuple(tensor.shape)}")

print("\nMean fusion weights:")
print(output["fusion_weights"].mean(dim=0).numpy())

print("\nEmbedding norms:")
print(
    output["shared_embedding"].norm(
        dim=1
    ).mean().item()
)

print("\nReal-data architecture test: PASSED")
