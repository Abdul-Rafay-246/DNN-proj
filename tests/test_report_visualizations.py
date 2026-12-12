"""Protect report aggregation from misleading seed and denominator handling."""
import unittest

import numpy as np
import pandas as pd

from scripts.visualize_new_run import aggregate_repairs, group_bootstrap, paired_psnr, pareto_mask, seed_summary


class ReportAggregationTests(unittest.TestCase):
    def test_group_bootstrap_retains_all_pairs_and_handles_unequal_group_sizes(self):
        delta = pd.Series([1., 1., 3.], index=["a", "b", "c"])
        groups = pd.Series({"c": "g2", "a": "g1", "b": "g1"})
        stats = group_bootstrap(delta, groups)
        self.assertAlmostEqual(stats["mean_delta_db"], 5 / 3)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["pairs"], 3)
        self.assertEqual(stats["lower_95"], 1.)
        self.assertEqual(stats["upper_95"], 3.)

    def test_one_source_group_cannot_supply_a_group_sampling_interval(self):
        stats = group_bootstrap(pd.Series([1., 3.]), pd.Series(["g1", "g1"]))
        self.assertEqual(stats["mean_delta_db"], 2.)
        self.assertTrue(np.isnan(stats["lower_95"]))
        self.assertTrue(np.isnan(stats["upper_95"]))

    def test_paired_scores_align_case_ids_despite_different_row_order(self):
        frame = pd.DataFrame({"case": ["b", "a", "a", "b"],
                              "method": ["candidate", "reference", "candidate", "reference"],
                              "psnr": [32., 30., 31., 35.]})
        delta = paired_psnr(frame, "candidate", "reference")
        self.assertEqual(delta.loc["a"], 1.)
        self.assertEqual(delta.loc["b"], -3.)

    def test_paired_scores_refuse_missing_comparison_cases(self):
        frame = pd.DataFrame({"case": ["a", "a", "b"],
                              "method": ["candidate", "reference", "candidate"],
                              "psnr": [31., 30., 32.]})
        with self.assertRaisesRegex(ValueError, "matching"):
            paired_psnr(frame, "candidate", "reference")

    def test_seed_means_have_equal_weight_and_sample_sd(self):
        frame = pd.DataFrame({"method": ["a"] * 4, "seed": [0, 0, 0, 1], "psnr": [10, 10, 10, 20]})
        summary = seed_summary(frame, "psnr").loc["a"]
        self.assertEqual(summary["mean"], 15)
        self.assertAlmostEqual(summary["std"], np.sqrt(50))
        self.assertEqual(summary["count"], 2)

    def test_pareto_ties_remain_and_a_dominated_point_is_removed(self):
        np.testing.assert_array_equal(pareto_mask([30, 30, 29, 32], [10, 10, 12, 20]), [True, True, False, True])

    def test_repair_counts_pool_frames_and_preserve_undefined_rates(self):
        rows = [{"policy": "a", "defective": False, "edited": True, "harmful_edit": True, "improved": False}]
        rows += [{"policy": "a", "defective": False, "edited": False, "harmful_edit": False, "improved": False}] * 9
        pooled = aggregate_repairs(pd.DataFrame(rows)).loc["a"]
        self.assertEqual(pooled["clean_frames"], 10)
        self.assertAlmostEqual(pooled["clean_harmful_edit_rate"], .1)
        self.assertTrue(np.isnan(pooled["defect_improvement_rate"]))
        self.assertEqual(pooled["edit_precision_for_known_defects"], 0)


if __name__ == "__main__":
    unittest.main()
