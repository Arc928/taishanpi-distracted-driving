"""Checks that config/current.yaml points at real, consistent artifacts."""
import tempfile
import unittest
from pathlib import Path

import yaml

from core import config as current_config
from core import registry
from core.labels import NAMES, PHONE_NAMES


class CurrentConfigTests(unittest.TestCase):
    def test_weights_exist_and_hash_matches(self):
        path = current_config.weights_path(verify=True)
        self.assertTrue(path.is_file())

    def test_dataset_classes_match_fixed_ids(self):
        data = yaml.safe_load(current_config.dataset_path().read_text(encoding='utf-8'))
        self.assertEqual(data['names'], NAMES)

    def test_values_in_allowed_range(self):
        self.assertEqual(current_config.imgsz(), 640)
        self.assertTrue(0.1 <= current_config.confidence() <= 0.95)

    def test_rejects_non_640_imgsz(self):
        bad = dict(current_config.load(), imgsz=960)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'current.yaml'
            path.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '640'):
                current_config.load(path)

    def test_scenario_c_config_valid_and_weights_match_hash(self):
        self.assertIn(current_config.default_engine(), ('e2e', 'scenario_c'))
        sc = current_config.scenario_c()
        self.assertIsNotNone(sc)
        self.assertTrue(current_config.scenario_c_phone_weights(verify=True).is_file())
        self.assertTrue(current_config.scenario_c_pose_weights(verify=True).is_file())
        data = yaml.safe_load(current_config.scenario_c_dataset_path().read_text(encoding='utf-8'))
        self.assertEqual(data['names'], PHONE_NAMES)
        self.assertEqual(registry.entry(sc['dataset'])['status'], 'active')
        self.assertTrue(0.1 <= current_config.scenario_c_confidence() <= 0.95)

    def test_rejects_invalid_default_engine_and_scenario_c(self):
        base = dict(current_config.load())
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / 'bad_engine.yaml'
            p1.write_text(yaml.safe_dump({**base, 'default_engine': 'unknown'}, allow_unicode=True), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'default_engine'):
                current_config.load(p1)

            no_sc = {k: v for k, v in base.items() if k != 'scenario_c'}
            no_sc['default_engine'] = 'scenario_c'
            p2 = Path(tmp) / 'missing_sc.yaml'
            p2.write_text(yaml.safe_dump(no_sc, allow_unicode=True), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'scenario_c'):
                current_config.load(p2)

            bad_sc = dict(base)
            bad_sc['scenario_c'] = {**base['scenario_c'], 'confidence': 0.05}
            p3 = Path(tmp) / 'bad_sc_conf.yaml'
            p3.write_text(yaml.safe_dump(bad_sc, allow_unicode=True), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'confidence'):
                current_config.load(p3)


if __name__ == '__main__':
    unittest.main()
