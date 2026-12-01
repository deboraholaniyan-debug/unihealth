# Six-modality UniHealth proof-of-concept architecture

## Implementation

`unihealth.six_modality.SixModalityEncoder` provides a fixed-order, six-branch
feature encoder and quality-aware fusion layer. `SixModalityUniHealth` adds the
existing causal temporal Transformer and prediction head.

The fixed order is:

1. `text`
2. `image`
3. `audio`
4. `video`
5. `tabular` (demographics, clinical context and laboratory summaries)
6. `physiological` (waveform/vital-sign features)

Every branch returns a 512-dimensional L2-normalised embedding by default.
Fusion uses the embedding, three quality descriptors, and an availability mask.
Unavailable branches receive zero fusion weight; weights are normalised over
the available branches only. Each sample must have at least one available
modality.

## Two supported branch interfaces

### 1. Pre-extracted feature vectors

Pass an `input_dims` entry for each modality. The model creates a trainable
MLP encoder for that modality. Inputs are tensors shaped `[B, D]` for a
single landmark or `[B, T, D]` for temporal input.

This interface is suitable for integrating existing feature extraction
outputs, once each dataset's feature matrix has been prepared and its
feature dimension is confirmed.

### 2. Modality-specific backbone adapters

For any modality, provide a module through `backbone_encoders`. It must accept
the supplied modality inputs and return a tensor shaped `[B, 512]`. The
existing adapters in `unihealth.multimodal_extensions` can be used where
their backbone and projection dimensions match the selected pretrained model.

A modality can use either an MLP feature encoder or a supplied backbone
encoder. Every one of the six modalities must have one of these definitions
at model construction time.

## Minimal feature-level example

```python
import torch
from unihealth.six_modality import SixModalityUniHealth

# Replace these illustrative dimensions with dimensions measured from
# the actual prepared feature matrices. They are not dataset claims.
input_dims = {
    "text": 768,
    "image": 1024,
    "audio": 768,
    "video": 9,
    "tabular": 207,
    "physiological": 51,
}

model = SixModalityUniHealth(input_dims=input_dims)

batch_size, sequence_length = 2, 4
modality_inputs = {
    name: torch.randn(batch_size, sequence_length, dim)
    for name, dim in input_dims.items()
}
qualities = {
    name: torch.rand(batch_size, sequence_length, 3)
    for name in input_dims
}
availability = {
    name: torch.ones(batch_size, sequence_length, dtype=torch.bool)
    for name in input_dims
}
time_hours = torch.arange(sequence_length).float().repeat(batch_size, 1) * 6

output = model(
    modality_inputs=modality_inputs,
    qualities=qualities,
    availability=availability,
    time_hours=time_hours,
)
print(output["shared_embedding"].shape)  # [2, 4, 512]
print(output["fusion_weights"].shape)    # [2, 4, 6]
print(output["logits"].shape)            # [2, 4]
```

The dimensions in this example are placeholders based on the current project
history and must be checked against the actual feature arrays before use.
In particular, the text branch has not yet been empirically trained, and the
video pathway currently contains exploratory ROI-derived signals rather than
a trained video foundation encoder. The six-branch architecture does not
automatically load or fine-tune the existing branch checkpoints.

## Missing modalities

A modality may be omitted from `modality_inputs` or set to `None` when it is
absent for the entire batch. For per-sample or per-landmark missingness, pass
its input tensor and set the corresponding `availability` entries to `False`.
Quality descriptors have shape `[B, 3]` for a single landmark or `[B, T, 3]`
for temporal input. Missing quality values default to zero.

The model rejects a sample/landmark for which all six modalities are
unavailable. Padded temporal positions should be marked in `padding_mask`
when calling the temporal model.

## Scope of the current proof of concept

The new module provides the six-branch architecture and synthetic
forward/backward tests. It does not establish patient-level pairing between
the independently sourced datasets, does not automatically create a
common six-modality cohort, and does not demonstrate six-modality clinical
prediction performance. The current eICU structured-tabular/physiological pathway remains a separate
empirical pathway until real, appropriately aligned
inputs are prepared.

The original two-modality `UniHealthEncoder` and `UniHealthEndToEnd` classes
are unchanged so existing checkpoints and experiments are not disrupted.
