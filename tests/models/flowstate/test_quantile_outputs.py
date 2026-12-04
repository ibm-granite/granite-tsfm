# Copyright contributors to the TSFM project
#

from unittest.mock import patch

import pytest
import torch

from tsfm_public.models.flowstate.configuration_flowstate import FlowStateConfig
from tsfm_public.models.flowstate.modeling_flowstate import FlowStateForPrediction, FlowStateModelOutput


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        ([0.1, 0.5, 0.9], [-4.0, 0.0, 4.0]),
        ([0.9, 0.1, 0.5], [4.0, -4.0, 0.0]),
    ],
)
def test_preserves_decoder_quantiles(levels, expected):
    model = FlowStateForPrediction(FlowStateConfig(quantiles=levels, batch_first=True))
    # One decoder patch with crossing predictions at two forecast steps.
    values = torch.tensor([4.0, -4.0, 0.0]).view(1, 1, 3, 1, 1)
    steps = torch.arange(2).view(1, 1, 1, 2, 1)
    decoded = FlowStateModelOutput(last_hidden_state=values + steps)
    with patch.object(model.model, "forward", return_value=decoded):
        result = model(torch.ones(1, 8, 1), prediction_length=2, prediction_type="median")

    expected_quantiles = torch.tensor(expected).view(1, 3, 1, 1) + steps[0]
    torch.testing.assert_close(result.quantile_outputs, expected_quantiles)
    torch.testing.assert_close(result.prediction_outputs, expected_quantiles[:, levels.index(0.5)])
