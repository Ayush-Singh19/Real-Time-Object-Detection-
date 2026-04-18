from __future__ import annotations

import unittest
from pathlib import Path

from app.config import app_config_from_dict, default_config, load_config


class ConfigTests(unittest.TestCase):
    def test_default_config_has_expected_defaults(self) -> None:
        config = default_config()
        self.assertEqual(config.model.imgsz, 640)
        self.assertEqual(config.tracker.name, "deepsort")
        self.assertFalse(config.output.show)

    def test_load_webcam_config(self) -> None:
        config = load_config(Path("configs/webcam.yaml"))
        self.assertEqual(config.source.uri, "0")
        self.assertTrue(config.output.show)
        self.assertEqual(config.output.port, 8000)
        self.assertEqual(config.model.backend, "ultralytics")

    def test_prompt_labels_are_normalized_from_csv(self) -> None:
        config = app_config_from_dict({"model": {"backend": "grounding-dino", "prompt_labels": "pen, pencil,charger"}})
        self.assertEqual(config.model.backend, "grounding-dino")
        self.assertEqual(config.model.prompt_labels, ["pen", "pencil", "charger"])


if __name__ == "__main__":
    unittest.main()
