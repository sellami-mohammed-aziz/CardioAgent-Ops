import unittest
from pathlib import Path

import torch

from app import segmentation
from app.inference_service import DEFAULT_BUNDLE_DIR
from app.main import app
from app.resnet_model import ResNet18Img


class InferenceModuleTests(unittest.TestCase):
    def test_asgi_entrypoint_is_importable(self):
        routes = {route.path for route in app.routes}
        self.assertIn("/health", routes)
        self.assertIn("/predict", routes)

    def test_segmentation_contract_is_available(self):
        self.assertEqual(segmentation.SR, 2000)
        self.assertEqual(
            segmentation.build_cycles([0, 200, 400], 1.0),
            [(0, 200), (200, 400)],
        )

    def test_bundle_is_resolved_from_application_root(self):
        expected = Path(__file__).resolve().parents[1] / "final_bundle"
        self.assertEqual(DEFAULT_BUNDLE_DIR, expected)

    def test_resnet_model_accepts_cycle_images(self):
        model = ResNet18Img(pretrained=False, size=64)
        with torch.no_grad():
            output = model(torch.zeros(1, 1, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
