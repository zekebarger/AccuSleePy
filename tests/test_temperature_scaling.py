"""Tests for accusleepy/temperature_scaling.py"""

import pytest
import torch
from torch.nn import functional as F

from accusleepy.constants import IMAGE_HEIGHT
from accusleepy.models import SSANN
from accusleepy.temperature_scaling import ModelWithTemperature


class TestModelWithTemperature:
    """Tests for ModelWithTemperature wrapper"""

    def test_init(self):
        """Wrapper instantiates correctly"""
        base_model = SSANN(n_classes=3)
        model = ModelWithTemperature(base_model)

        # Check model is wrapped
        assert hasattr(model, "model")
        assert model.model is base_model
        # Check temperature parameter exists and is initialized to 1.5
        assert hasattr(model, "temperature")
        assert model.temperature.item() == 1.5
        # Temperature should be a trainable parameter
        assert model.temperature.requires_grad

    def test_temperature_scale(self):
        """Logits scaled by temperature"""
        base_model = SSANN(n_classes=3)
        model = ModelWithTemperature(base_model)

        # Set a specific temperature for testing
        temperature = 2.0
        model.temperature.data = torch.tensor([temperature])

        # Create sample logits
        batch_size = 4
        n_classes = 3
        logits = torch.randn(batch_size, n_classes)

        scaled_logits = model.temperature_scale(logits)

        # Scaled logits should be logits / temperature
        expected = logits / temperature
        torch.testing.assert_close(scaled_logits, expected)

    def test_forward(self):
        """Forward pass applies temperature scaling"""
        n_classes = 3
        batch_size = 4
        epochs_per_img = 9

        base_model = SSANN(n_classes=n_classes)
        model = ModelWithTemperature(base_model)
        model.eval()

        # Create input tensor
        x = torch.randn(batch_size, 1, IMAGE_HEIGHT, epochs_per_img)

        with torch.no_grad():
            output = model(x)

        # Output shape should match n_classes
        assert output.shape == (batch_size, n_classes)

        # Verify that temperature scaling is applied
        # Get raw logits from base model
        with torch.no_grad():
            raw_logits = base_model(x)
            expected = raw_logits / model.temperature.item()

        torch.testing.assert_close(output, expected)

    def test_set_temperature(self):
        """The temperature minimizes the loss for the calibration set"""
        generator = torch.Generator().manual_seed(0)
        images = torch.randint(
            0, 256, (300, 1, IMAGE_HEIGHT, 9), dtype=torch.uint8, generator=generator
        )
        base_model = SSANN(n_classes=3).eval()
        with torch.no_grad():
            # use realistic values, since the images are random
            scale = 6 / base_model(images).std()
            base_model.fc1.weight *= scale
            base_model.fc1.bias *= scale
            logits = base_model(images)
            # the model is overconfident, so its output should be divided by 3
            p = torch.softmax(logits / 3, dim=1)
        labels = torch.multinomial(p, 1, generator=generator).squeeze(1)
        model = ModelWithTemperature(base_model)

        model.set_temperature(
            list(zip(images.split(64), labels.split(64), strict=True))
        )

        model.cpu()
        assert model.temperature.requires_grad
        temperature = model.temperature.item()
        assert temperature == pytest.approx(3, rel=0.5)

        def get_loss(t):
            return F.cross_entropy(logits.double() / t, labels).item()

        assert get_loss(temperature) <= get_loss(temperature * 0.98)
        assert get_loss(temperature) <= get_loss(temperature * 1.02)
