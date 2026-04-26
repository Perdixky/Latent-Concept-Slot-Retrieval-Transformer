import math
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.losses import (
    answer_nll,
    budget_loss,
    contrastive_loss,
    distillation_kl,
    entropy_loss,
    slot_diversity_loss,
)
from lcslot.training_plan import default_training_plan


class LossTests(unittest.TestCase):
    def test_budget_and_answer_losses(self):
        self.assertAlmostEqual(budget_loss(selected_count=3, weight=0.2), 0.6)
        self.assertAlmostEqual(answer_nll(probability=0.5), -math.log(0.5))

    def test_diversity_loss_penalizes_aligned_slots_more_than_orthogonal_slots(self):
        aligned = slot_diversity_loss([[1.0, 0.0], [1.0, 0.0]])
        orthogonal = slot_diversity_loss([[1.0, 0.0], [0.0, 1.0]])

        self.assertGreater(aligned, orthogonal)
        self.assertAlmostEqual(orthogonal, 0.0)

    def test_entropy_and_distillation_losses(self):
        self.assertAlmostEqual(entropy_loss([0.5, 0.5]), math.log(2.0))
        self.assertAlmostEqual(distillation_kl([0.5, 0.5], [0.5, 0.5]), 0.0)

    def test_contrastive_loss_prefers_positive_over_negative(self):
        good = contrastive_loss(query=[1.0, 0.0], positive_key=[1.0, 0.0], negative_keys=[[0.0, 1.0]])
        bad = contrastive_loss(query=[0.0, 1.0], positive_key=[1.0, 0.0], negative_keys=[[0.0, 1.0]])

        self.assertLess(good, bad)

    def test_default_training_plan_has_ordered_phases(self):
        plan = default_training_plan()

        self.assertEqual([phase.name for phase in plan.phases], [
            "memory_encoder",
            "concept_slots",
            "slot_driven_retrieval",
            "end_to_end",
        ])


if __name__ == "__main__":
    unittest.main()
