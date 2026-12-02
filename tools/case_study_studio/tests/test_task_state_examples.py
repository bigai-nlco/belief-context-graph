import json
import unittest
from pathlib import Path

from tools.case_study_studio.build_task_state_examples import (
    ATTEMPTS,
    EXAMPLES,
    RUN,
    archive_frame,
    before_frame,
)

STUDIO = Path(__file__).resolve().parents[1]


class TaskStateGalleryTests(unittest.TestCase):
    def test_two_timelines_end_with_a_post_report_checklist_not_an_injection(self) -> None:
        data = json.loads((STUDIO / "task-state-examples.json").read_text())
        self.assertEqual((data["run"], data["benchmark"]), ("RUN-0054", "drb2"))
        self.assertEqual(data["run"], RUN)
        self.assertEqual({c["id"] for c in data["cases"]}, {"23", "119"})
        expected = {"119": ([2, 5, 8], ["covered"] * 5), "23": ([1, 4, 6], ["partial"] * 3 + ["covered"] * 2)}
        for c in data["cases"]:
            task = c["id"]
            *before, archive = c["stages"]
            self.assertEqual([s["call"] for s in before], list(EXAMPLES[task]["calls"]))
            self.assertEqual([len(s["items"]) for s in before], expected[task][0])
            for s in before:
                self.assertEqual(s["phase"], "before")
                self.assertGreater(s["snapshotLine"], 0)
                self.assertTrue(s["requestLines"])
                self.assertTrue(s["injection"].startswith("<task_state>"))
                self.assertTrue(s["injection"].endswith("</task_state>"))
                self.assertNotIn("organized", s)
                for item in s["items"]:
                    self.assertIn(f'- [B{item["refs"][0]}]', s["injection"])
            self.assertEqual((archive["phase"], archive["afterCall"]), ("archive", before[-1]["call"]))
            self.assertGreater(archive["ingested"], before[-1]["ingested"])
            self.assertGreater(archive["snapshotLine"], before[-1]["snapshotLine"])
            self.assertGreater(archive["flushLine"], max(before[-1]["requestLines"]))
            self.assertNotIn("injection", archive)
            self.assertNotIn("call", archive)
            self.assertEqual([x["status"] for x in archive["items"]], expected[task][1])
            self.assertEqual([x["text"] for x in archive["items"]], [x["item"] for x in archive["organized"]["deliverables"]])
            for s in c["stages"]:
                self.assertEqual(set(s["beliefs"]), {str(i) for x in s["items"] for i in x["refs"]})
                self.assertTrue(all(x["text"] for x in s["beliefs"].values()))
        by_task = {c["id"]: c["stages"] for c in data["cases"]}
        self.assertEqual(by_task["23"][1]["requestLines"], [11, 12])  # Same input, logged twice.
        self.assertEqual([x["similar"] for x in by_task["119"][1]["items"]], [1, 1, 0, 0, 0])

    def test_same_call_number_does_not_make_final_state_visible_to_agent(self) -> None:
        raw = '<task_state>\n## Task state\n' + ATTEMPTS + '\n- [B7] (+1 similar) web_search: "A &amp; B" → blocked\n</task_state>'
        audit = {"call": 5, "problem_id": "abc", "graph_n_turns_ingested": 10,
                 "task_state": {"injected": True, "source_node_ids": [7]}, "task_state_message": {"role": "user", "content": raw}}
        n = {"id": 7, "belief": "source", "tool_name": "web_search", "role": "assistant"}
        snap = {"problem_id": "abc", "n_turns_ingested": 10, "nodes": [n], "task_state": {}}
        record = {"call": 5, "snapshot_scope": "acknowledged_update", "problem_id": "abc", "stream_turn_index": 9, "snapshot": snap}
        display = before_frame(audit, record, {7: "label"}, "title")
        self.assertEqual(display["items"][0]["text"], "A & B")
        self.assertEqual(display["injection"], raw)
        for change in ({"call": 6}, {"problem_id": "xyz"}, {"stream_turn_index": 10}, {"snapshot": {**snap, "nodes": []}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                before_frame(audit, {**record, **change}, {7: "label"}, "title")
        with self.assertRaises(ValueError):
            before_frame({**audit, "task_state": {"injected": True, "source_node_ids": [8]}}, record, {7: "label"}, "")
        with self.assertRaises(ValueError):
            before_frame({**audit, "task_state_message": {"role": "assistant", "content": raw}}, record, {7: "label"}, "")
        flush = {"event": "final_graph_flush", "status": "ok", "problem_id": "abc", "graph_turns_written": 1}
        with self.assertRaises(ValueError):
            archive_frame(audit, flush, record, {}, "title")
        final = {**record, "stream_turn_index": 10, "snapshot": {**snap, "n_turns_ingested": 11,
                 "task_state": {"organized": {"deliverables": [{"item": "item", "status": "partial", "evidence_ids": [7]}]}}}}
        self.assertNotIn("injection", archive_frame(audit, flush, final, {"item": "label"}, "title"))
        with self.assertRaises(ValueError):
            archive_frame(audit, {**flush, "status": "error"}, final, {"item": "label"}, "title")
        with self.assertRaises(ValueError):
            before_frame(audit, final, {7: "label"}, "")
