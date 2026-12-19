from types import SimpleNamespace

import pytest
import torch

from slang_adaptation.config import compose_config
from slang_adaptation.training import update


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, labels):
        targets = labels[labels != -100]
        return SimpleNamespace(loss=(self.weight - targets).square().mean())


@pytest.mark.parametrize("size", [1, 2, 4])
def test_accumulation_matches_concatenated_batch(size):
    labels = torch.tensor(
        [[1.0, -100.0, -100.0], [2.0, 3.0, 4.0], [-1.0, 0.0, -100.0], [7.0, 5.0, 4.0]]
    )[:size]
    cfg = compose_config().model

    def step(window):
        model = Toy()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        result = update(
            model, window, opt, torch.amp.GradScaler("cuda", enabled=False), cfg
        )
        return (*result, model.weight.item())

    combined = step([{"labels": labels}])
    accumulated = step([{"labels": row} for row in labels])
    assert accumulated == pytest.approx(combined)
