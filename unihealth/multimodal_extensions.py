from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


MODALITIES = (
    "clinical",
    "physiological",
    "text",
    "image",
    "audio",
    "video",
)


class ProjectedBackboneEncoder(nn.Module):
    """Adapts a modality-specific backbone to the shared latent space."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        embedding_dim: int = 512,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def _extract_features(self, output, attention_mask=None):
        if isinstance(output, torch.Tensor):
            features = output
        elif getattr(output, "last_hidden_state", None) is not None:
            features = output.last_hidden_state
        elif getattr(output, "pooler_output", None) is not None:
            features = output.pooler_output
        else:
            raise ValueError(
                "Backbone must return a tensor, last_hidden_state "
                "or pooler_output."
            )

        if features.ndim == 2:
            return features

        if features.ndim == 3:
            if (
                attention_mask is not None
                and attention_mask.ndim == 2
                and attention_mask.shape == features.shape[:2]
            ):
                mask = attention_mask.to(features.dtype).unsqueeze(-1)
                return (
                    (features * mask).sum(dim=1)
                    / mask.sum(dim=1).clamp(min=1.0)
                )
            return features.mean(dim=1)

        if features.ndim == 4:
            return features.mean(dim=(2, 3))

        if features.ndim == 5:
            return features.mean(dim=(2, 3, 4))

        raise ValueError(
            f"Unsupported backbone output shape: {features.shape}"
        )

    def forward(self, attention_mask=None, **inputs):
        output = self.backbone(**inputs)

        features = self._extract_features(
            output,
            attention_mask=attention_mask,
        )

        embeddings = self.projection(features)
        return F.normalize(embeddings, p=2, dim=-1)


class ClinicalTextEncoder(ProjectedBackboneEncoder):
    """ClinicalBERT adapter. Expected hidden size: commonly 768."""

    def forward(self, input_ids, attention_mask=None, **kwargs):
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        features = self._extract_features(output, attention_mask)
        return F.normalize(self.projection(features), p=2, dim=-1)

    def _encode_text(self, input_ids, attention_mask, kwargs):
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        features = self._extract_features(output, attention_mask)
        return F.normalize(self.projection(features), p=2, dim=-1)


class MedicalImageEncoder(ProjectedBackboneEncoder):
    """DenseNet-121 adapter. Expected feature dimension: 1024."""

    def forward(self, images):
        output = self.backbone(images)
        features = self._extract_features(output)
        return F.normalize(self.projection(features), p=2, dim=-1)


class AudioEncoder(ProjectedBackboneEncoder):
    """wav2vec 2.0 adapter. Expected hidden size: commonly 768."""

    def forward(self, input_values, attention_mask=None):
        output = self.backbone(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        features = self._extract_features(output, attention_mask)
        return F.normalize(self.projection(features), p=2, dim=-1)


class VideoEncoder(ProjectedBackboneEncoder):
    """VideoMAE adapter. Expected hidden size: commonly 768."""

    def forward(self, pixel_values, attention_mask=None):
        output = self.backbone(pixel_values=pixel_values)
        features = self._extract_features(output, attention_mask)
        return F.normalize(self.projection(features), p=2, dim=-1)


class MultimodalExtensionBank(nn.Module):
    """Holds the four additional modality-specific encoders."""

    def __init__(
        self,
        text_encoder,
        image_encoder,
        audio_encoder,
        video_encoder,
    ):
        super().__init__()

        self.encoders = nn.ModuleDict({
            "text": text_encoder,
            "image": image_encoder,
            "audio": audio_encoder,
            "video": video_encoder,
        })

    def forward(self, modality_inputs):
        embeddings = {}

        for modality, encoder in self.encoders.items():
            if modality not in modality_inputs:
                continue

            embeddings[modality] = encoder(
                **modality_inputs[modality]
            )

        return embeddings


class QualityAwareMultimodalFusion(nn.Module):
    """Quality-aware fusion across all six modality embeddings."""

    def __init__(self, embedding_dim=512, quality_dim=3):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(embedding_dim + quality_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, embeddings, qualities, availability):
        if not embeddings:
            raise ValueError("No modality embeddings were provided.")

        modalities = list(embeddings.keys())

        if any(name not in MODALITIES for name in modalities):
            raise ValueError("Unknown modality supplied.")

        vectors = torch.stack(
            [embeddings[name] for name in modalities],
            dim=1,
        )

        quality = torch.stack(
            [qualities[name] for name in modalities],
            dim=1,
        ).to(vectors.dtype)

        available = torch.stack(
            [availability[name] for name in modalities],
            dim=1,
        ).bool()

        if not available.any(dim=1).all():
            raise ValueError(
                "Every sample must have at least one available modality."
            )

        gate_input = torch.cat([vectors, quality], dim=-1)
        scores = self.gate(gate_input).squeeze(-1)

        scores = scores.masked_fill(~available, float("-inf"))
        weights = torch.softmax(scores, dim=1)

        fused = torch.sum(
            vectors * weights.unsqueeze(-1),
            dim=1,
        )

        fused = F.normalize(fused, p=2, dim=-1)

        return {
            "shared_embedding": fused,
            "fusion_weights": weights,
            "modalities": modalities,
        }


# ---------------------------------------------------------
# Synthetic architecture smoke test (no pretrained weights)
# ---------------------------------------------------------

class FakeSequenceBackbone(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

    def forward(self, **inputs):
        tensor = next(iter(inputs.values()))
        batch_size = tensor.shape[0]
        sequence_length = 6

        return type("Output", (), {
            "last_hidden_state": torch.randn(
                batch_size,
                sequence_length,
                self.hidden_dim,
                device=tensor.device,
            )
        })()


class FakeImageBackbone(nn.Module):
    def forward(self, images):
        return torch.randn(
            images.shape[0], 1024, 7, 7,
            device=images.device,
        )


def architecture_smoke_test():
    batch_size = 4
    device = torch.device("cpu")

    bank = MultimodalExtensionBank(
        text_encoder=ClinicalTextEncoder(
            FakeSequenceBackbone(768), 768
        ),
        image_encoder=MedicalImageEncoder(
            FakeImageBackbone(), 1024
        ),
        audio_encoder=AudioEncoder(
            FakeSequenceBackbone(768), 768
        ),
        video_encoder=VideoEncoder(
            FakeSequenceBackbone(768), 768
        ),
    ).to(device)

    inputs = {
        "text": {
            "input_ids": torch.randint(0, 100, (batch_size, 32)),
            "attention_mask": torch.ones(batch_size, 6),
        },
        "image": {
            "images": torch.randn(batch_size, 3, 224, 224),
        },
        "audio": {
            "input_values": torch.randn(batch_size, 16000),
        },
        "video": {
            "pixel_values": torch.randn(
                batch_size, 16, 3, 224, 224
            ),
        },
    }

    extension_embeddings = bank(inputs)

    # Simulate outputs from the existing trained branches.
    all_embeddings = {
        "clinical": F.normalize(
            torch.randn(batch_size, 512), dim=-1
        ),
        "physiological": F.normalize(
            torch.randn(batch_size, 512), dim=-1
        ),
        **extension_embeddings,
    }

    qualities = {
        name: torch.rand(batch_size, 3)
        for name in all_embeddings
    }

    availability = {
        name: torch.ones(batch_size, dtype=torch.bool)
        for name in all_embeddings
    }

    fusion = QualityAwareMultimodalFusion().to(device)
    result = fusion(
        all_embeddings,
        qualities,
        availability,
    )

    print("\n========== UNIHealth MULTIMODAL SMOKE TEST ==========")

    for name, embedding in all_embeddings.items():
        print(f"{name}: {tuple(embedding.shape)}")

    print(
        "Fused embedding:",
        tuple(result["shared_embedding"].shape),
    )
    print(
        "Fusion weights:",
        tuple(result["fusion_weights"].shape),
    )

    assert result["shared_embedding"].shape == (batch_size, 512)
    assert result["fusion_weights"].shape == (batch_size, 6)
    assert torch.isfinite(result["shared_embedding"]).all()

    print("\nAll four extension branches and six-modality fusion passed.")


if __name__ == "__main__":
    architecture_smoke_test()
