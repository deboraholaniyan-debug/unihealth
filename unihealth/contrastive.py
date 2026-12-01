import torch
import torch.nn.functional as F


def patient_aware_contrastive_loss(
    clinical_embeddings: torch.Tensor,
    physiological_embeddings: torch.Tensor,
    patient_ids: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Symmetric cross-modal InfoNCE loss.

    Matching rows represent clinical and physiological observations
    from the same ICU landmark.

    Other landmarks belonging to the same patient are excluded
    from negative-pair comparisons.
    """

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if clinical_embeddings.shape != physiological_embeddings.shape:
        raise ValueError("Embedding dimensions must match.")

    batch_size = clinical_embeddings.shape[0]

    if batch_size < 2:
        raise ValueError("Batch must contain at least two samples.")

    if patient_ids.shape[0] != batch_size:
        raise ValueError("Patient ID count must match batch size.")

    if torch.unique(patient_ids).numel() < 2:
        raise ValueError("Batch must contain at least two distinct patients.")

    clinical_z = F.normalize(clinical_embeddings, dim=1)
    physiological_z = F.normalize(physiological_embeddings, dim=1)

    logits = torch.matmul(
        clinical_z,
        physiological_z.T,
    ) / temperature

    same_patient = patient_ids.unsqueeze(0) == patient_ids.unsqueeze(1)

    # Keep matching landmark pairs and exclude other landmarks
    # belonging to the same patient from the negative set.
    diagonal = torch.eye(
        batch_size,
        dtype=torch.bool,
        device=logits.device,
    )

    allowed_pairs = (~same_patient) | diagonal

    # Every anchor must have at least one negative from another patient.
    if not ((~same_patient).any(dim=1)).all():
        raise ValueError(
            "Each sample must have at least one different-patient negative."
        )

    masked_logits = logits.masked_fill(
        ~allowed_pairs,
        torch.finfo(logits.dtype).min,
    )

    targets = torch.arange(batch_size, device=logits.device)

    clinical_to_physiological = F.cross_entropy(
        masked_logits,
        targets,
    )

    physiological_to_clinical = F.cross_entropy(
        masked_logits.T,
        targets,
    )

    return (
        clinical_to_physiological
        + physiological_to_clinical
    ) / 2
