import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.memory import MemoryBank
from lcslot.retrieval import GroupedContextBuilder, RetrievedChunk, RetrievalGroup, SlotDrivenRetriever


class RetrievalTests(unittest.TestCase):
    def test_retrieval_groups_by_relevance_and_sorts_each_group_by_time_without_dedup(self):
        bank = MemoryBank()
        early = bank.append("early shared chunk", [0.6, 0.6], [1.0, 0.0], timestamp=1)
        late = bank.append("late slot chunk", [1.2, 0.1], [0.8, 0.2], timestamp=3)
        middle = bank.append("middle other chunk", [0.0, 1.0], [0.0, 1.0], timestamp=2)

        retriever = SlotDrivenRetriever(top_k=2)
        groups = retriever.retrieve_groups(
            queries=[[1.0, 0.0], [0.0, 1.0]],
            memory=bank,
            slot_ids=["architecture", "training"],
        )

        self.assertEqual(groups[0].slot_id, "architecture")
        self.assertEqual([item.entry for item in groups[0].items], [early, late])
        self.assertEqual([item.entry for item in groups[1].items], [early, middle])
        self.assertEqual(groups[0].items[0].entry.text, groups[1].items[0].entry.text)

    def test_context_builder_preserves_explicit_duplicate_chunks_inside_a_group(self):
        bank = MemoryBank()
        chunk = bank.append("same chunk is evidence twice", [1.0], [1.0], timestamp=5)
        group = RetrievalGroup(
            slot_id="slot-a",
            relevance=2.0,
            items=[
                RetrievedChunk(entry=chunk, score=1.0, query_index=0),
                RetrievedChunk(entry=chunk, score=0.9, query_index=1),
            ],
        )

        rendered = GroupedContextBuilder().render([group])

        self.assertEqual(rendered.count("same chunk is evidence twice"), 2)


if __name__ == "__main__":
    unittest.main()
