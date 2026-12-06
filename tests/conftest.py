import pytest
import torch

from transformer_nmt.config import get_config
from transformer_nmt.model import Transformer


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return Transformer(get_config("tiny")).eval()
