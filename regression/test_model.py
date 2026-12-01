import io
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from regression.model import FittedRegressor, build_model, fit


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        rng = np.random.default_rng(2026)
        self.train_images = rng.standard_normal((35, 64, 64)).astype(np.float32)
        self.train_targets = np.column_stack((np.linspace(0.2, 0.9, 35), np.linspace(10, 80, 35)))
        self.val_images = rng.standard_normal((3, 64, 64)).astype(np.float32)
        self.val_targets = np.array([[0.23, 21], [0.38, 45], [0.81, 64]])

    def fit(self, architecture, **kwargs):
        options = {"seed": 2, "device": "cpu", "epochs": 2, **kwargs}
        return fit(
            architecture,
            self.train_images,
            self.train_targets,
            self.val_images,
            self.val_targets,
            **options,
        )

    def test_architecture_shapes_and_counts(self):
        images = torch.randn(2, 1, 64, 64)
        for architecture, expected in (("cnn", 139730), ("cnn_shared", 139762), ("mlp", 135330), ("residual", 142306)):
            with self.subTest(architecture=architecture):
                model = build_model(architecture)
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                self.assertEqual(tuple(model(images).shape), (2, 2))

        model = build_model("cnn")
        features = images
        for stage, shape in zip(
            model.encoder[:3], ((16, 32, 32), (32, 16, 16), (64, 8, 8)), strict=True
        ):
            features = stage(features)
            self.assertEqual(tuple(features.shape[1:]), shape)
        torch.testing.assert_close(model.encoder[3](features), nn.AdaptiveAvgPool2d((4, 4))(features))

    def test_residual_starts_with_identical_shared_weights(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            plain = build_model("cnn")
            torch.random.default_generator.manual_seed(12)
            residual = build_model("residual")
        for name, plain_weights in plain.state_dict().items():
            torch.testing.assert_close(plain_weights, residual.state_dict()[name], rtol=0, atol=0)
        for stage in residual.encoder[:3]:
            self.assertEqual(stage.shortcut.kernel_size, (1, 1))
            self.assertIsNone(stage.shortcut.bias)

    def test_shared_head_starts_with_identical_encoder_weights(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            plain = build_model("cnn")
            torch.random.default_generator.manual_seed(12)
            shared = build_model("cnn_shared")
        for name, weights in plain.encoder.state_dict().items():
            torch.testing.assert_close(weights, shared[0].state_dict()[name], rtol=0, atol=0)

    def test_training_reproducibility_and_checkpoint_round_trip(self):
        fitted = self.fit("mlp")
        repeated = self.fit("mlp")
        self.assertEqual(fitted.history, repeated.history)
        self.assertEqual(
            fitted.best_epoch, min(fitted.history, key=lambda entry: entry["validation_loss"])["epoch"]
        )
        np.testing.assert_array_equal(fitted.target_mean, self.train_targets.mean(axis=0))
        np.testing.assert_array_equal(fitted.target_std, self.train_targets.std(axis=0))
        predictions = fitted.predict(self.val_images)
        np.testing.assert_array_equal(predictions, repeated.predict(self.val_images))
        best = fitted.history[fitted.best_epoch - 1]
        error = (predictions - self.val_targets) / fitted.target_std
        self.assertAlmostEqual(best["validation_loss"], np.square(error).mean(), places=6)

        checkpoint = io.BytesIO()
        torch.save(fitted.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = FittedRegressor.from_state_dict(torch.load(checkpoint, weights_only=True))
        np.testing.assert_array_equal(restored.predict(self.val_images), predictions)
        self.assertEqual(restored.config, fitted.config)
        self.assertEqual(restored.best_epoch, fitted.best_epoch)
        self.assertEqual(restored.predict(self.val_images[:0]).shape, (0, 2))

    def test_early_stopping_keeps_earliest_tied_epoch(self):
        with patch("regression.model.LEARNING_RATE", 0.0):
            fitted = self.fit("mlp", epochs=6, patience=2)
        self.assertEqual(fitted.best_epoch, 1)
        self.assertEqual(len(fitted.history), 3)
        self.assertEqual(len({entry["validation_loss"] for entry in fitted.history}), 1)

    def test_rejects_invalid_training_data(self):
        self.train_targets[:, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "nonzero variance"):
            self.fit("mlp")
        self.train_images = self.train_images[:, :63]
        with self.assertRaisesRegex(ValueError, "shape"):
            self.fit("mlp")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_training_with_deterministic_algorithms(self):
        for architecture in ("cnn", "cnn_shared", "mlp", "residual"):
            with self.subTest(architecture=architecture):
                fitted = self.fit(architecture, device="cuda", epochs=1)
                self.assertEqual(fitted.best_epoch, 1)
                self.assertTrue(np.isfinite(fitted.predict(self.val_images)).all())


if __name__ == "__main__":
    unittest.main()
