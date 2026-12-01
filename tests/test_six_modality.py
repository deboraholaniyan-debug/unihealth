import torch
import pytest

from unihealth.six_modality import (
    MODALITY_ORDER,
    SixModalityEncoder,
    SixModalityUniHealth,
)


INPUT_DIMS = {
    "text": 24,
    "image": 32,
    "audio": 20,
    "video": 16,
    "tabular": 12,
    "physiological": 10,
}


def make_inputs(batch=3, sequence=None):
    shape = (batch,) if sequence is None else (batch, sequence)
    return {
        name: torch.randn(*shape, dim)
        for name, dim in INPUT_DIMS.items()
    }


def test_six_modality_encoder_fixed_order_and_shapes():
    model = SixModalityEncoder(INPUT_DIMS)
    output = model(make_inputs(batch=4))

    assert output["modality_order"] == MODALITY_ORDER
    assert output["shared_embedding"].shape == (4, 512)
    assert output["fusion_weights"].shape == (4, 6)
    assert output["availability"].shape == (4, 6)
    assert torch.allclose(
        output["fusion_weights"].sum(dim=1),
        torch.ones(4),
        atol=1e-6,
    )
    assert torch.isfinite(output["shared_embedding"]).all()


def test_missing_modalities_are_masked_and_weights_renormalise():
    model = SixModalityEncoder(INPUT_DIMS)
    inputs = make_inputs(batch=3)
    inputs["text"] = None
    inputs["video"] = None

    output = model(inputs)
    assert not output["availability"][:, 0].any()
    assert not output["availability"][:, 3].any()
    assert torch.equal(output["fusion_weights"][:, 0], torch.zeros(3))
    assert torch.equal(output["fusion_weights"][:, 3], torch.zeros(3))
    assert torch.allclose(
        output["fusion_weights"].sum(dim=1),
        torch.ones(3),
        atol=1e-6,
    )


def test_per_sample_availability_mask_is_respected():
    model = SixModalityEncoder(INPUT_DIMS)
    inputs = make_inputs(batch=2)
    availability = {
        name: torch.ones(2, dtype=torch.bool)
        for name in MODALITY_ORDER
    }
    availability["audio"] = torch.tensor([False, True])

    output = model(inputs, availability=availability)
    assert torch.equal(
        output["fusion_weights"][:, 2],
        torch.tensor([0.0, output["fusion_weights"][1, 2].item()]),
    )


def test_all_modalities_unavailable_raises():
    model = SixModalityEncoder(INPUT_DIMS)
    inputs = {name: None for name in MODALITY_ORDER}
    with pytest.raises(ValueError, match="at least one available modality"):
        model(inputs, batch_size=2)


def test_temporal_six_modality_forward_and_backward():
    torch.manual_seed(7)
    model = SixModalityUniHealth(
        input_dims=INPUT_DIMS,
        num_temporal_layers=1,
        dropout=0.0,
    )
    inputs = make_inputs(batch=2, sequence=3)
    inputs["video"] = None

    qualities = {
        name: torch.rand(2, 3, 3)
        for name in MODALITY_ORDER
    }
    availability = {
        name: torch.ones(2, 3, dtype=torch.bool)
        for name in MODALITY_ORDER
    }
    availability["video"] = torch.zeros(2, 3, dtype=torch.bool)

    times = torch.tensor([[0.0, 6.0, 12.0], [0.0, 6.0, 12.0]])
    output = model(
        modality_inputs=inputs,
        qualities=qualities,
        availability=availability,
        time_hours=times,
    )

    assert output["shared_embedding"].shape == (2, 3, 512)
    assert output["fusion_weights"].shape == (2, 3, 6)
    assert output["logits"].shape == (2, 3)
    assert not output["availability"][:, :, 3].any()
    assert torch.isfinite(output["logits"]).all()

    loss = output["logits"].square().mean()
    loss.backward()

    assert model.representation.encoders["tabular"].encoder[0].weight.grad is not None
    assert model.representation.encoders["text"].encoder[0].weight.grad is not None


def test_quality_shape_is_validated():
    model = SixModalityEncoder(INPUT_DIMS)
    inputs = make_inputs(batch=2)
    bad_quality = {"text": torch.ones(2, 2)}
    with pytest.raises(ValueError, match="quality must have shape"):
        model(inputs, qualities=bad_quality)
