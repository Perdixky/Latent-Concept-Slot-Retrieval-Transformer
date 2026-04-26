import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.slots import ConceptSlots


class ConceptSlotsTests(unittest.TestCase):
    def test_update_assigns_input_mostly_to_best_matching_slot(self):
        slots = ConceptSlots(vectors=[[1.0, 0.0], [0.0, 1.0]], retention=0.5)

        result = slots.update([0.9, 0.1])

        self.assertGreater(result.assignments[0], result.assignments[1])
        self.assertAlmostEqual(sum(result.assignments), 1.0)
        self.assertGreater(result.updated.vectors[0][0], 1.0)
        self.assertLess(result.updated.vectors[1][1], 1.1)

    def test_retention_gate_limits_unassigned_slot_pollution(self):
        slots = ConceptSlots(vectors=[[1.0, 0.0], [0.0, 1.0]], retention=0.9)

        result = slots.update([1.0, 0.0])

        self.assertGreater(result.updated.vectors[0][0], result.updated.vectors[1][0])
        self.assertGreater(result.updated.vectors[1][1], 0.9)


if __name__ == "__main__":
    unittest.main()
