import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.pipeline import LatentConceptSlotRetrievalTransformer


class PipelineTests(unittest.TestCase):
    def test_observe_then_retrieve_builds_grouped_context_without_global_dedup(self):
        model = LatentConceptSlotRetrievalTransformer(slot_count=2, dim=3, top_k=2)

        model.observe("architecture uses latent concept slots", timestamp=1)
        model.observe("training uses contrastive hard negatives", timestamp=2)
        model.observe("retrieval must preserve duplicate chunks", timestamp=3)

        groups = model.retrieve_for_question("how should retrieval context be organized?")
        rendered = model.render_context(groups)

        self.assertEqual(len(model.memory.entries), 3)
        self.assertEqual(len(groups), 2)
        self.assertIn("[group slot=", rendered)
        self.assertIn("retrieval must preserve duplicate chunks", rendered)
        self.assertGreaterEqual(rendered.count("[chunk index="), 4)


if __name__ == "__main__":
    unittest.main()
