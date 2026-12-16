"""Run the test suite in float64, as the experiments do."""

import torch

torch.set_default_dtype(torch.float64)
