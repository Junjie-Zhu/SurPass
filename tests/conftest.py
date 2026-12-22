import pytest
import torch

from src.data.collate import collate_samples
from src.data.dataset import inference_features
from src.model.surpass import SurPass


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(7)


@pytest.fixture
def tiny_model():
    return SurPass(token_dim=32, num_layers=2, num_heads=4, condition_dim=16,
                   time_dim=16, index_dim=8, plm_dim=0, num_registers=2, distance_bins=8)


@pytest.fixture
def batch():
    samples = []
    for name, sequences in [("mono", ["ACDEFG"]), ("multi", ["GHIK", "LMN", "PQ"])]:
        sample = inference_features(name, sequences)
        coords = torch.randn(len(sample["mask"]), 3) * 10.0
        sample["coords"] = coords - coords.mean(0)
        samples.append(sample)
    return collate_samples(samples)
