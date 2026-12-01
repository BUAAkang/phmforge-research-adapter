import json
import unittest

from phmforge_bench import ibm99
from phmforge_bench import ibm99_react as study


class StudyReactTests(unittest.TestCase):
    def test_frozen_model_budget_and_known_seeds(self):
        protocol = ibm99.read(study.PROTOCOL)
        self.assertEqual(set(protocol["wall_seconds"]), set(ibm99.read(ibm99.MANIFEST)["tasks"]))
        self.assertEqual(list(protocol["wall_seconds"].values()).count(1800), 24)
        self.assertEqual(list(protocol["wall_seconds"].values()).count(3600), 75)
        messages = study.initial_messages("question")
        packet = study.request_body(protocol["models"]["4b"], "4b", "bess_fault_005", 1, messages, [])
        self.assertEqual([m["role"] for m in packet["messages"]], ["system", "user"])
        self.assertEqual(packet["seed"], 1767395359)
        self.assertEqual(study.seed_for("4b", "bess_fault_005", 2), 1229613584)
        self.assertEqual(packet["max_tokens"], 8192)
        self.assertFalse(packet["cache_prompt"])
        self.assertFalse(packet["stream"])
        self.assertNotIn("tool_choice", packet)

    def test_project_only_matching_unparseable_action(self):
        raw = "broken"
        try:
            json.loads(raw)
        except json.JSONDecodeError as err:
            error = {"isError": True, "message": str(err)}
        call = {"id": "c1", "type": "function", "function": {"name": "tool", "arguments": raw}}
        assistant = study.assistant_message({"tool_calls": [call], "content": None, "reasoning_content": "private"})
        history = [assistant, study.tool_message(call, error)]
        wire = study.wire_history(history)
        self.assertEqual(json.loads(wire[0]["tool_calls"][0]["function"]["arguments"]), {"_unparsed_model_arguments": "broken"})
        self.assertEqual(history[0]["tool_calls"][0]["function"]["arguments"], raw)
        unrelated = [assistant, study.tool_message(call, {"isError": True, "message": "other"})]
        self.assertEqual(study.wire_history(unrelated), unrelated)
        self.assertEqual(set(assistant), {"role", "content", "tool_calls"})
