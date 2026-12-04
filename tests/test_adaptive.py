"""Behavioral checks for routing safety and the preservation of original frames."""
import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from dataclasses import replace

import numpy as np

from src.adaptive import AdaptiveInterpolator, RoutingConfig
from src.pipeline import System
from src.course_experiment import PairPredictionCache, final_policy_error, freeze_validation_policy


class ExperimentProtocolTests(unittest.TestCase):
    def test_freezing_refuses_test_or_incomplete_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for status, split in (("complete", "vimeo_test"), ("running", "vimeo_val")):
                (root / "manifest.json").write_text(json.dumps({"status": status, "arguments": {"split": split}}))
                with self.assertRaisesRegex(ValueError, "completed vimeo_val"):
                    freeze_validation_policy(root, root / "frozen.json")
                self.assertFalse((root / "frozen.json").exists())

    def test_quality_cache_reuses_only_identical_pair_objects(self):
        calls = []
        def predict(a, b):
            calls.append((a, b))
            return {"frame": a + b}
        cache = PairPredictionCache(predict)
        a = np.zeros((4, 4, 3), np.uint8)
        b = np.ones_like(a)
        first = cache.interpolate(a, b)
        self.assertIs(first, cache.interpolate(a, b))
        self.assertEqual(len(calls), 1)
        cache.interpolate(a.copy(), b)
        self.assertEqual(len(calls), 2)
        cache.interpolate(b, a)
        self.assertEqual(len(calls), 3)

    def test_test_requires_explicit_final_and_matching_frozen_policy(self):
        policy = {"frozen": True, "validation_split": "vimeo_val", "student_sha256": "abc",
                  "uncertainty_sha256": "thresholds", "slim_sha256": "slim",
                  "implementation_sha256": {"src/adaptive.py": "code"}, "policy": {"static_threshold": .003}}
        policy["routing_sha256"] = hashlib.sha256(json.dumps(policy["policy"], sort_keys=True).encode()).hexdigest()
        self.assertIsNotNone(final_policy_error("vimeo_test", False, policy, "abc"))
        self.assertIsNotNone(final_policy_error("vimeo_test", True, {}, "abc"))
        self.assertIsNotNone(final_policy_error("vimeo_test", True, policy, "changed"))
        self.assertIsNotNone(final_policy_error("vimeo_test", True, policy, "abc", "changed"))
        self.assertIsNotNone(final_policy_error("vimeo_test", True, policy, "abc", "thresholds", "changed"))
        self.assertIsNotNone(final_policy_error("vimeo_test", True, policy, "abc", "thresholds", "slim", {"src/adaptive.py": "changed"}))
        self.assertIsNone(final_policy_error("vimeo_test", True, policy, "abc", "thresholds", "slim", {"src/adaptive.py": "code"}))
        policy["policy"]["static_threshold"] = .5
        self.assertIsNotNone(final_policy_error("vimeo_test", True, policy, "abc", "thresholds", "slim", {"src/adaptive.py": "code"}))
        self.assertIsNone(final_policy_error("vimeo_val", False, {}, "abc"))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.calls = 0

        def neural(a, b):
            self.calls += 1
            return {"frame": np.full_like(a, 127), "decision": "reject", "u": .2}

        self.neural = neural
        self.config = RoutingConfig()

    def test_static_input_skips_model_without_fabricating_uncertainty(self):
        frame = np.zeros((128, 192, 3), np.uint8)
        result = AdaptiveInterpolator(self.neural).interpolate(frame, frame)
        np.testing.assert_array_equal(result["frame"], frame)
        self.assertEqual(self.calls, 0)
        self.assertIsNone(result["u"])

    def test_small_motion_is_not_lost_in_global_mean(self):
        a = np.zeros((128, 192, 3), np.uint8)
        b = a.copy()
        b[50:54, 50:54] = 255
        full = AdaptiveInterpolator(self.neural).interpolate(a, b)
        cheap = AdaptiveInterpolator(self.neural, replace(self.config, spatial_guard=False)).interpolate(a, b)
        self.assertEqual(full["route"], "student")
        self.assertEqual(cheap["route"], "static_blend")
        self.assertEqual(self.calls, 1)

    def test_cut_does_not_hallucinate_a_bridge(self):
        a = np.full((32, 32, 3), 20, np.uint8)
        b = np.full_like(a, 230)
        result = AdaptiveInterpolator(self.neural).interpolate(a, b)
        self.assertEqual(result["decision"], "reject")
        np.testing.assert_array_equal(result["frame"], a)
        self.assertEqual(self.calls, 0)

    def test_large_pixel_change_alone_does_not_trigger_cut(self):
        checker = (np.indices((32, 32)).sum(0) % 2 * 255).astype(np.uint8)
        a = np.repeat(checker[..., None], 3, axis=2)
        result = AdaptiveInterpolator(self.neural).interpolate(a, 255 - a)
        self.assertEqual(result["route"], "student")

    def test_uncertainty_ablation_is_independent(self):
        a = np.zeros((32, 32, 3), np.uint8)
        b = np.full_like(a, 30)
        enabled = AdaptiveInterpolator(self.neural).interpolate(a, b)
        disabled = AdaptiveInterpolator(self.neural, replace(self.config, uncertainty_guard=False)).interpolate(a, b)
        self.assertEqual(enabled["decision"], "reject")
        self.assertEqual(disabled["decision"], "insert")

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            RoutingConfig(static_threshold=float("nan"))


class RepairPreservationTests(unittest.TestCase):
    def system(self, guarded):
        system = System.__new__(System)
        system.qc = object()
        system.cal = {"reject_conf_threshold": .5}
        system.qc_label = lambda previous, current: ("glitch" if current[0, 0, 0] == 20 else "clean", .99)
        system.interpolate = lambda a, b: {"frame": np.full_like(a, 255), "decision": "reject", "u": .2,
                                           "b": np.full(a.shape[:2], .2, np.float32)}
        system.router = AdaptiveInterpolator(system.interpolate, RoutingConfig(cut_guard=False, static_shortcut=False)) if guarded else None
        return system

    def test_uncertain_repair_preserves_original_and_flags_review(self):
        inputs = [np.full((32, 32, 3), value, np.uint8) for value in (0, 20, 40)]
        original, _ = self.system(False).process(inputs)
        guarded, log = self.system(True).process(inputs)
        self.assertEqual(len(guarded), 5)
        self.assertTrue(np.all(original[2] == 255))  # Existing behavior is retained without the opt-in policy.
        np.testing.assert_array_equal(guarded[2], inputs[1])
        self.assertIn("vetoed", log[2]["action"])
        self.assertIn("FLAGGED", log[2]["action"])

    def test_confident_repair_requires_independent_residual_evidence(self):
        inputs = [np.full((32, 32, 3), value, np.uint8) for value in (0, 20, 40)]
        system = self.system(True)
        # A confident prediction matching the observation provides no reason to replace it.
        system.interpolate = lambda a, b: {"frame": np.full_like(a, 21), "decision": "insert", "u": .01,
                                           "b": np.full(a.shape[:2], .01, np.float32)}
        guarded, log = system.process(inputs)
        np.testing.assert_array_equal(guarded[2], inputs[1])
        self.assertIn("insufficient residual evidence", log[2]["action"])
        # Strong disagreement plus low uncertainty still permits a repair.
        system.interpolate = lambda a, b: {"frame": np.full_like(a, 128), "decision": "insert", "u": .01,
                                           "b": np.full(a.shape[:2], .01, np.float32)}
        repaired, log = system.process(inputs)
        self.assertTrue(np.all(repaired[2] == 128))
        self.assertIn("auto-repaired", log[2]["action"])

    def test_frozen_class_requires_an_observed_repeat(self):
        system = self.system(True)
        system.qc_label = lambda previous, current: ("frozen", .99)
        # Low predicted risk alone must not justify repairing a non-repeated source frame.
        system.interpolate = lambda a, b: {"frame": np.full_like(a, 128), "decision": "insert", "u": .01,
                                           "b": np.full(a.shape[:2], .01, np.float32)}
        inputs = [np.full((32, 32, 3), value, np.uint8) for value in (0, 20, 40)]
        output, log = system.process(inputs)
        np.testing.assert_array_equal(output[2], inputs[1])
        self.assertIn("repeat not verified", log[2]["action"])
        # A true repeat can be repaired even when its difference from a candidate is small.
        inputs[1] = inputs[0].copy()
        system.interpolate = lambda a, b: {"frame": np.full_like(a, 1), "decision": "insert", "u": .01,
                                           "b": np.full(a.shape[:2], .01, np.float32)}
        output, log = system.process(inputs)
        self.assertTrue(np.all(output[2] == 1))
        self.assertIn("auto-repaired", log[2]["action"])


if __name__ == "__main__":
    unittest.main()
