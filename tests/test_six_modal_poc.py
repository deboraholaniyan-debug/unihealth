import numpy as np
import torch

from unihealth.six_modality import MODALITY_ORDER, SixModalityEncoder
from unihealth.six_modal_poc import SixModalityPredictor


def test_six_modality_poc_fuses_and_predicts():
    torch.manual_seed(7)
    encoder = SixModalityEncoder(input_dims={m: 8 for m in MODALITY_ORDER})
    model = SixModalityPredictor(encoder).eval()
    n = 5
    inputs = {m: torch.randn(n, 8) for m in MODALITY_ORDER}
    qualities = {m: torch.rand(n, 3) for m in MODALITY_ORDER}
    availability = {m: torch.ones(n, dtype=torch.bool) for m in MODALITY_ORDER}
    availability["video"][0] = False
    with torch.no_grad():
        result = model(inputs, qualities, availability)
    assert result["shared_embedding"].shape == (n, 512)
    assert result["logits"].shape == (n,)
    assert result["fusion_weights"].shape == (n, 6)
    assert torch.allclose(result["fusion_weights"].sum(dim=1), torch.ones(n), atol=1e-6)
    assert result["fusion_weights"][0, MODALITY_ORDER.index("video")] == 0


def test_resampling_is_seeded_and_does_not_modify_source():
    from types import SimpleNamespace
    from unihealth.six_modal_poc import _resample_independent

    cohort = SimpleNamespace(
        modality="image",
        features=np.arange(30, dtype=np.float32).reshape(10, 3),
        quality=np.ones((10, 3), dtype=np.float32),
        availability=np.ones(10, dtype=bool),
    )
    original = cohort.features.copy()
    a = _resample_independent(cohort, 20, np.random.default_rng(11))
    b = _resample_independent(cohort, 20, np.random.default_rng(11))
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[3], b[3])
    assert np.array_equal(cohort.features, original)
    assert a[0].shape == (20, 3)
