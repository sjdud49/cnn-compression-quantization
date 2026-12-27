import unittest
import torch
from experiment import CNN, int8_ptq, pruned_model
from torch.utils.data import TensorDataset
from types import SimpleNamespace


class SmokeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_output_shape(self):
        self.assertEqual(CNN()(torch.randn(2, 3, 32, 32)).shape, (2, 10))

    def test_pruning(self):
        model = pruned_model(CNN(), .5)
        self.assertEqual((model.conv1.weight == 0).sum().item(), model.conv1.weight.numel() // 2)

    def test_real_int8(self):
        engine = "fbgemm" if "fbgemm" in torch.backends.quantized.supported_engines else "qnnpack"
        if engine not in torch.backends.quantized.supported_engines:
            self.skipTest("CPU quantization backend unavailable")
        torch.backends.quantized.engine = engine
        ds = TensorDataset(torch.randn(8, 3, 32, 32), torch.zeros(8, dtype=torch.long))
        args = SimpleNamespace(backend=engine, batch_size=4, seed=42, calibration_batches=2)
        model = int8_ptq(CNN().eval(), ds, args)
        self.assertEqual(model.conv1.weight().dtype, torch.qint8)
        self.assertTrue(torch.isfinite(model(ds.tensors[0])).all())


if __name__ == "__main__":
    unittest.main()
