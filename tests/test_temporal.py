"""Shape and gradient tests for the actual recurrent model implementations."""
import unittest
import torch
from utils.temporal import TemporalClassifier


class TemporalTests(unittest.TestCase):
    def test_lstm_and_gru_shape_gradients(self):
        for kind in ['lstm','gru']:
            model=TemporalClassifier(kind)
            inputs=torch.randn(2,30,99)
            output=model(inputs)
            self.assertEqual(tuple(output.shape),(2,3))
            torch.nn.functional.cross_entropy(output,torch.tensor([0,2])).backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_recurrent_parameter_counts(self):
        self.assertEqual(sum(parameter.numel() for parameter in TemporalClassifier('lstm').parameters()),17123)
        self.assertEqual(sum(parameter.numel() for parameter in TemporalClassifier('gru').parameters()),12867)
