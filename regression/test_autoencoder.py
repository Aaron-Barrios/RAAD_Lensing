"""Checks for matched controls, observation pairing and restoration metrics."""

from types import SimpleNamespace
import unittest

import numpy as np

from regression.autoencoder_report import reconstruction_metrics

try:
    import torch
except ImportError:
    torch = None


class RestorationMetricTest(unittest.TestCase):
    def test_identity_and_noisy_pairs_broadcast_over_draws(self):
        clean = np.zeros((1, 2, 64, 64), dtype=np.float32)
        clean[..., 32, 32] = 1
        result = reconstruction_metrics(clean, np.concatenate((clean, clean + .03)))
        self.assertEqual(result["ssim"].shape, (2, 2))
        np.testing.assert_allclose(result["ssim"][0], 1)
        np.testing.assert_allclose(result["radius_mae_px"][0], 0)
        np.testing.assert_allclose(result["asymmetry_mae"][0], 0)
        np.testing.assert_allclose(result["psnr_db"][1], -20 * np.log10(.03), rtol=1e-6)
        self.assertTrue(np.all(result["ssim"][1] < 1))


@unittest.skipIf(torch is None, "PyTorch required")
class AutoencoderTest(unittest.TestCase):
    def test_encoder_initialization_matches_and_decoder_has_both_outputs(self):
        from regression.autoencoder import make_model

        direct = make_model("direct", 0, "cpu")
        joint = make_model("joint_1", 0, "cpu")
        for name, value in direct.state_dict().items():
            torch.testing.assert_close(value, joint.state_dict()[name], atol=0, rtol=0)
        with torch.inference_mode():
            pred, reconstruction = joint(torch.zeros(2, 1, 64, 64))
        self.assertEqual(pred.shape, (2, 2))
        self.assertEqual(reconstruction.shape, (2, 1, 64, 64))

    def test_noise_is_fixed_amplitude_paired_and_partition_order_independent(self):
        from regression.autoencoder_run import observation

        dataset = SimpleNamespace(ids=np.array([50, 25]), images={})
        blurred = {20: np.stack((np.zeros((64, 64)), np.full((64, 64), 2))).astype(np.float32)}
        rows = np.array([0, 1])
        low = observation(dataset, blurred, .5, "20-low", 4, rows)
        high = observation(dataset, blurred, .5, "20-high", 4, rows)
        np.testing.assert_allclose(high - blurred[20], 5 * (low - blurred[20]), atol=6e-7)
        np.testing.assert_array_equal(low[::-1], observation(dataset, blurred, .5, "20-low", 4, rows[::-1]))
        self.assertFalse(np.array_equal(low, observation(dataset, blurred, .5, "20-low", 5, rows)))
        np.testing.assert_array_equal(blurred[20], observation(dataset, blurred, .5, "20-noise0", 7, rows))


if __name__ == "__main__":
    unittest.main()
