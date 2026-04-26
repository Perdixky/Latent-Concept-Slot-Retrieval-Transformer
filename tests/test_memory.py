import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.memory import MemoryBank
from lcslot.vector import dot, softmax


class MemoryBankTests(unittest.TestCase):
    def test_append_preserves_chunk_vectors_time_and_metadata(self):
        bank = MemoryBank()

        first = bank.append(
            text="define concept slots",
            key=[1.0, 0.0],
            value=[0.5, 0.5],
            timestamp=10,
            metadata={"speaker": "user"},
        )
        second = bank.append(
            text="discuss retrieval queries",
            key=[0.0, 1.0],
            value=[0.2, 0.8],
            timestamp=11,
            metadata={"speaker": "assistant"},
        )

        self.assertEqual(first.index, 0)
        self.assertEqual(second.index, 1)
        self.assertEqual(bank.entries[0].text, "define concept slots")
        self.assertEqual(bank.entries[1].metadata["speaker"], "assistant")
        self.assertEqual(bank.keys(), [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(bank.values(), [[0.5, 0.5], [0.2, 0.8]])

    def test_vector_helpers_are_stable(self):
        self.assertAlmostEqual(dot([1.0, 2.0], [3.0, 4.0]), 11.0)
        weights = softmax([0.0, 0.0])
        self.assertEqual(len(weights), 2)
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertAlmostEqual(weights[0], 0.5)


if __name__ == "__main__":
    unittest.main()
