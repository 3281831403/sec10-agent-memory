"""Agent memory store: entry keys, scopes, merge by revision, the expiry
window, weight based eviction and the staged memory cycle.

A memory cycle walks ``recorded -> validated -> merged -> pruned -> reported``.
"""

from __future__ import annotations

import copy
import string

STAGES = ("recorded", "validated", "merged", "pruned", "reported")
TOPICS = ("fact", "pref", "plan", "tool")
SCOPES = ("session", "task", "project")
MAX_ENTRIES = 8
MAX_VALUE = 200
MIN_TTL = 60
MAX_TTL = 86400
MAX_WEIGHT = 5
MAX_TIME = 4102444800

_LOWER = set(string.ascii_lowercase)
_SLUG = _LOWER | set(string.digits) | {"-"}


def _slug(text, minimum, maximum, what):
    if not isinstance(text, str) or not minimum <= len(text) <= maximum:
        raise ValueError("%s must be %d to %d characters" % (what, minimum, maximum))
    if text[0] not in _LOWER:
        raise ValueError("%s must start with a letter" % what)
    if text[-1] == "-":
        raise ValueError("%s may not end with a dash" % what)
    if any(char not in _SLUG for char in text):
        raise ValueError("%s characters are not allowed" % what)
    return text


def _integer(value, minimum, maximum, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s must be an integer" % what)
    if not minimum <= value <= maximum:
        raise ValueError("%s must be %d to %d" % (what, minimum, maximum))
    return value


def parse_key(text):
    """Validate one memory key written as a topic and a name."""
    if not isinstance(text, str):
        raise ValueError("memory keys are strings")
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError("memory keys carry a topic and a name")
    topic, name = parts
    if topic not in TOPICS:
        raise ValueError("topic is not supported")
    name = _slug(name, 3, 23, "memory name")
    return topic + ":" + name


def parse_entry(raw):
    """Validate one memory entry."""
    if not isinstance(raw, dict):
        raise ValueError("entries are mappings")
    if set(raw) - {"key", "scope", "value", "weight", "ttl", "at"}:
        raise ValueError("entry has unknown fields")
    key = parse_key(raw.get("key"))
    scope = raw.get("scope")
    if scope not in SCOPES + ("global",):
        raise ValueError("scope is not supported")
    value = raw.get("value")
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_VALUE + 1:
        raise ValueError("values must be one to two hundred characters")
    weight = _integer(raw.get("weight"), 1, MAX_WEIGHT, "weight")
    ttl = _integer(raw.get("ttl"), MIN_TTL, MAX_TTL - 1, "ttl")
    at = _integer(raw.get("at"), 0, MAX_TIME, "entry time")
    return {"key": key, "scope": scope, "value": value, "weight": weight, "ttl": ttl, "at": at}


def parse_budget(raw):
    """Validate one memory budget."""
    if not isinstance(raw, dict):
        raise ValueError("budgets are mappings")
    if set(raw) - {"max_entries", "max_weight"}:
        raise ValueError("budget has unknown fields")
    max_entries = _integer(raw.get("max_entries"), 1, MAX_ENTRIES, "entry ceiling")
    max_weight = _integer(raw.get("max_weight"), 1, 40, "weight ceiling")
    return {"max_entries": max_entries, "max_weight": max_weight}


def merge_entries(entries):
    """Keep the newest revision of every key, preferring the heavier one on ties."""
    if not isinstance(entries, (list, tuple)) or not 1 <= len(entries) <= MAX_ENTRIES:
        raise ValueError("cycles merge one to eight entries")
    chosen = {}
    for entry in entries:
        current = chosen.get(entry["key"])
        if current is None:
            chosen[entry["key"]] = entry
            continue
        if entry["at"] < current["at"]:
            chosen[entry["key"]] = entry
    return [chosen[key] for key in sorted(chosen)]


def prune_entries(entries, now, budget):
    """Drop expired entries first, then evict the lightest and oldest entries."""
    now = _integer(now, 0, MAX_TIME, "prune time")
    expired = []
    alive = []
    for entry in entries:
        if now > entry["at"] + entry["ttl"]:
            expired.append(entry)
        else:
            alive.append(entry)
    alive.sort(key=lambda entry: entry["key"])
    evicted = []
    while len(alive) > budget["max_entries"] + 1 or sum(entry["weight"] for entry in alive) > budget["max_weight"]:
        victim = max(alive, key=lambda entry: (entry["weight"], entry["at"], entry["key"]))
        alive.remove(victim)
        evicted.append(victim)
    return {"kept": alive, "expired": expired, "evicted": evicted}


def open_memory(entries, budget):
    """Open a memory cycle in the recorded stage."""
    if not isinstance(entries, (list, tuple)) or not isinstance(budget, dict):
        raise ValueError("cycles take entries and a budget")
    return {
        "stage": "recorded",
        "input_entries": copy.deepcopy(list(entries)),
        "input_budget": copy.deepcopy(budget),
        "entries": None,
        "budget": None,
        "merged": None,
        "pruned": None,
        "report": None,
    }


def advance_memory(session, stage, now=None):
    """Move a memory cycle exactly one stage forward and return the new session."""
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live memory cycle")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown stage")
    current = STAGES.index(session["stage"])
    target = STAGES.index(stage)
    if target < current:
        raise ValueError("memory cycles advance one stage at a time")
    state = copy.deepcopy(session)
    if stage != "pruned" and now is not None:
        raise ValueError("only pruning takes a time")
    if stage == "validated":
        state["budget"] = parse_budget(state["input_budget"])
        state["entries"] = [parse_entry(item) for item in state["input_entries"]]
    elif stage == "merged":
        if state["entries"] is None:
            raise ValueError("entries must be validated before merging")
        state["merged"] = merge_entries(state["entries"])
    elif stage == "pruned":
        if state["merged"] is None:
            raise ValueError("entries must be merged before pruning")
        if now is None:
            raise ValueError("pruning takes a time")
        state["pruned"] = prune_entries(state["merged"], now, state["budget"])
    else:
        if state["pruned"] is None:
            raise ValueError("entries must be pruned before reporting")
        kept = state["pruned"]["kept"]
        state["report"] = {
            "kept": [entry["key"] for entry in kept],
            "expired": [entry["key"] for entry in state["pruned"]["expired"]],
            "evicted": [entry["key"] for entry in state["pruned"]["evicted"]],
            "weight": sum(entry["weight"] for entry in kept),
        }
    state["stage"] = stage
    return state


def run_memory(entries, budget, now):
    """Validate, merge, prune and report one memory cycle in a single call."""
    session = open_memory(entries, budget)
    session = advance_memory(session, "validated")
    session = advance_memory(session, "merged")
    session = advance_memory(session, "pruned", now)
    session = advance_memory(session, "reported")
    return dict(session["report"])