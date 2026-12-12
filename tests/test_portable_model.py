"""The portable baseline must match the professor model, not merely its output shape."""
import unittest
import torch
from utils.core import baseline_class
from utils.models import PortableMLP


class PortableModelTests(unittest.TestCase):
    def test_parameters_and_outputs_match(self):
        torch.manual_seed(42);original=baseline_class()(2970,3)
        torch.manual_seed(42);portable=PortableMLP(2970,3)
        self.assertEqual(set(original.state_dict()),set(portable.state_dict()))
        for key,value in original.state_dict().items():
            torch.testing.assert_close(value,portable.state_dict()[key],rtol=0,atol=0)
        features=torch.randn(3,30,99)
        torch.testing.assert_close(original(features),portable(features),rtol=0,atol=0)
