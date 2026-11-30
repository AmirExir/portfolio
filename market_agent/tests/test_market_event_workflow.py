"""Verify isolated calendar polling, Telegram receipt handling and installer idempotence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

from market_agent.market_event_workflow import ACK, FILTER, FILTER_JS, POLL, SEND, STARTUP, TIMER, repair_market_event_workflow
from market_agent.tests.test_news_workflow import run_javascript


class MarketEventWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path("/path/to/market's checkout")
        self.workflow = {
            "nodes": [
                {"name": "Telegram News", "type": "n8n-nodes-base.telegram", "typeVersion": 1.1,
                 "credentials": {"telegramApi": {"id": "fixture"}}},
                {"name": "Build News Channel Payload", "parameters": {"jsCode": "  chat_id: '@fixture',"}},
            ],
            "connections": {"Original timer": {"main": [[{"node": "Original poll", "type": "main", "index": 0}]]}},
        }

    def test_branch_uses_existing_destination_credentials_and_shell_quotes_checkout(self) -> None:
        before = copy.deepcopy(self.workflow)
        graph, changes = repair_market_event_workflow(self.workflow, project_root=self.root)
        nodes = {node["name"]: node for node in graph["nodes"]}
        self.assertTrue(changes)
        self.assertEqual(self.workflow, before)
        self.assertEqual(graph["nodes"][:2], before["nodes"])
        self.assertEqual(graph["connections"]["Original timer"], before["connections"]["Original timer"])
        branch = (TIMER, POLL, FILTER, SEND, ACK)
        for source, destination in zip(branch, branch[1:]):
            self.assertEqual(graph["connections"][source]["main"], [[{"node": destination, "type": "main", "index": 0}]])
        self.assertNotIn(ACK, graph["connections"])
        self.assertEqual(nodes[SEND]["parameters"]["chatId"], "@fixture")
        self.assertEqual(nodes[SEND]["credentials"], nodes["Telegram News"]["credentials"])
        self.assertEqual(nodes[SEND]["onError"], "stopWorkflow")
        self.assertEqual(nodes[TIMER]["parameters"]["rule"]["interval"][0]["minutesInterval"], 30)
        self.assertEqual(nodes[STARTUP]["type"], "n8n-nodes-base.n8nTrigger")
        self.assertEqual(nodes[STARTUP]["typeVersion"], 1)
        self.assertEqual(nodes[STARTUP]["parameters"], {"events": ["init"]})
        self.assertEqual(graph["connections"][STARTUP], graph["connections"][TIMER])
        self.assertEqual(shlex.split(nodes[POLL]["parameters"]["command"])[:3], ["cd", str(self.root), "&&"])
        self.assertEqual(repair_market_event_workflow(graph, project_root=self.root), (graph, ()))
        graph["connections"][SEND] = {"main": [[], []]}
        with self.assertRaisesRegex(ValueError, "Unexpected destinations"):
            repair_market_event_workflow(graph, project_root=self.root)

    def test_dynamic_destination_can_be_set_explicitly(self) -> None:
        self.workflow["nodes"][1]["parameters"]["jsCode"] = "chat_id: $json.chat_id,"
        with self.assertRaisesRegex(ValueError, "market-event-chat-id"):
            repair_market_event_workflow(self.workflow, project_root=self.root)
        graph, _ = repair_market_event_workflow(self.workflow, project_root=self.root, chat_id="-1234")
        sender = next(node for node in graph["nodes"] if node["name"] == SEND)
        self.assertEqual(sender["parameters"]["chatId"], "-1234")

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to execute the n8n Code node")
    def test_no_send_without_due_items_and_no_acknowledgment_without_confirmation(self) -> None:
        self.assertEqual(run_javascript(FILTER_JS, {"stdout": '{"digest":{}}'}), [])
        token = "a" * 32
        digest = {"text": "Fixture <alert>", "token": token}
        self.assertEqual(run_javascript(FILTER_JS, {"stdout": json.dumps({"digest": digest})}),
                         [{"json": digest}])
        with self.assertRaises(subprocess.CalledProcessError):
            run_javascript(FILTER_JS, {"stdout": json.dumps({"digest": {**digest, "token": "unknown"}})})
        graph, _ = repair_market_event_workflow(self.workflow, project_root=self.root)
        ack = next(node["parameters"]["command"] for node in graph["nodes"] if node["name"] == ACK)
        expr = re.search(r"\{\{ (.+) \}\}", ack).group(1)
        code = "const $ = () => ({first: () => ({json: {token: '" + token + "'}})}); return " + expr
        self.assertEqual(run_javascript(code, {"ok": True, "result": {"message_id": 7}}), token)
        self.assertEqual(run_javascript(code, {"error": "no response"}), "missing-telegram-receipt")


if __name__ == "__main__":
    unittest.main()
