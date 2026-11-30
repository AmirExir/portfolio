"""Wire the half-hour market calendar poll and acknowledged delivery into n8n."""

from __future__ import annotations

import copy
import re
import shlex
from pathlib import Path
from typing import Any

from market_agent.n8n_workflow import TELEGRAM_HTML_TEXT_EXPRESSION

TIMER = "Check Market Event Calendar"
STARTUP = "Check Market Events on Startup"
POLL = "Refresh Market Event Report"
FILTER = "Select Due Market Alerts"
SEND = "Send Market Event Alert"
ACK = "Record Market Alert Delivery"

FILTER_JS = """const {digest} = JSON.parse($json.stdout);
if (!digest || typeof digest !== 'object') throw new Error('Missing market event digest.');
if (Object.keys(digest).length === 0) return [];
if (!/^[0-9a-f]{32}$/.test(digest.token) || typeof digest.text !== 'string' ||
    !digest.text.trim() || digest.text.length > 3900) throw new Error('Invalid market event digest.');
return [{json: {token: digest.token, text: digest.text}}];"""

_DESTINATION = r"(?:@[a-zA-Z0-9_]+|-?[1-9][0-9]*)"


def repair_market_event_workflow(
    workflow: dict[str, Any], *, project_root: Path, chat_id: str = "",
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Install independent event polling using the existing market news bot and destination."""
    if not project_root.is_absolute() or "{{" in str(project_root) or "}}" in str(project_root):
        raise ValueError("Set an absolute checkout path without n8n expression delimiters")
    repaired = copy.deepcopy(workflow)
    nodes, connections = repaired.get("nodes"), repaired.get("connections")
    if not isinstance(nodes, list) or not isinstance(connections, dict):
        raise ValueError("Expected workflow nodes and connections")
    by_name = {node["name"]: node for node in nodes}
    if len(by_name) != len(nodes):
        raise ValueError("Expected distinct workflow node names")
    sender = by_name.get("Telegram News", {})
    binding = sender.get("credentials", {}).get("telegramApi")
    if sender.get("type") != "n8n-nodes-base.telegram" or not binding:
        raise ValueError("The market news Telegram sender must have a credential binding")
    if not chat_id:
        payload = by_name.get("Build News Channel Payload", {}).get("parameters", {}).get("jsCode", "")
        matches = re.findall(rf"""^\s*chat_id:\s*['"]({_DESTINATION})['"],?\s*$""", payload, re.M)
        if len(matches) != 1:
            raise ValueError("Pass --market-event-chat-id for a workflow with a dynamic news destination")
        chat_id = matches[0]
    if not re.fullmatch(_DESTINATION, chat_id):
        raise ValueError("Invalid market event Telegram chat ID")
    command = f"cd {shlex.quote(str(project_root))} && ./.venv/bin/python -m market_agent.market_event_alerts"
    # The only runtime shell argument is a local hex token validated by FILTER.
    # A missing Telegram success response deliberately fails acknowledgment.
    receipt = ("{{ ($json.ok === true && Number.isSafeInteger($json.result?.message_id))"
               " ? $('" + FILTER + "').first().json.token : 'missing-telegram-receipt' }}")
    definitions = (
        (TIMER, "scheduleTrigger", 1.2, {"rule": {"interval": [{"field": "minutes", "minutesInterval": 30}]}}, {}),
        (POLL, "executeCommand", 1, {"command": command}, {}),
        (FILTER, "code", 2, {"mode": "runOnceForAllItems", "jsCode": FILTER_JS}, {}),
        (SEND, "telegram", sender["typeVersion"], {
            "resource": "message", "operation": "sendMessage", "chatId": chat_id,
            "text": TELEGRAM_HTML_TEXT_EXPRESSION, "replyMarkup": "none",
            "additionalFields": {"parse_mode": "HTML", "appendAttribution": False, "disable_web_page_preview": True},
        }, {"credentials": {"telegramApi": binding}, "onError": "stopWorkflow"}),
        (ACK, "executeCommand", 1, {"command": "=" + command + " --ack " + receipt}, {}),
        (STARTUP, "n8nTrigger", 1, {"events": ["init"]}, {}),
    )
    changes: list[str] = []
    for index, (name, kind, version, parameters, extra) in enumerate(definitions):
        node_id = "market-event-" + kind + "-" + str(index)
        config = {"type": f"n8n-nodes-base.{kind}", "typeVersion": version, "parameters": parameters, **extra}
        existing = by_name.get(name)
        if existing is None:
            if any(node.get("id") == node_id for node in nodes):
                raise ValueError(f"Workflow ID collision for {name}")
            position = [-2880, 1930] if name == STARTUP else [-2880 + index * 240, 1740]
            nodes.append({"id": node_id, "name": name, "position": position, **config})
            changes.append(f"add {name}")
        elif existing.get("id") != node_id:
            raise ValueError(f"Another workflow node already uses the name {name}")
        elif any(existing.get(key) != value for key, value in config.items()):
            existing.update(config)
            changes.append(f"update {name}")
    for name, destination in ((STARTUP, POLL), (TIMER, POLL), (POLL, FILTER), (FILTER, SEND), (SEND, ACK)):
        edge = {"main": [[{"node": destination, "type": "main", "index": 0}]]}
        if name in connections and connections[name] != edge:
            raise ValueError(f"Unexpected destinations for {name}")
        if name not in connections:
            connections[name] = edge
            changes.append(f"connect {name}")
    if any(connections.get(ACK, {}).get("main", [])):
        raise ValueError(f"Unexpected destinations for {ACK}")
    return repaired, tuple(changes)
