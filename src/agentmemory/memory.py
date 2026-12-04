"""Agent memory store: entry keys, revisions, the expiry window, weight based
eviction and the staged memory cycle.

A memory cycle walks ``recorded -> validated -> merged -> pruned -> reported``.
Every stage may only be reached by advancing exactly one step; only the
``pruned`` stage takes a time parameter.
"""

from __future__ import annotations

import copy
import string

STAGES = ("recorded", "validated", "merged", "pruned", "reported")
TOPICS = ("fact", "pref", "plan", "tool")
SCOPES = ("session", "task", "project")

MAX_ENTRIES = 8
MAX_VALUE = 200
MIN_NAME = 3
MAX_NAME = 24
MIN_TTL = 60
MAX_TTL = 86400
MIN_WEIGHT = 1
MAX_WEIGHT = 5
MAX_BUDGET_WEIGHT = 40

_LOWER = set(string.ascii_lowercase)
_SLUG = _LOWER | set(string.digits) | {"-"}


def _slug(text, minimum, maximum, what):
    if not isinstance(text, str) or not minimum <= len(text) <= maximum:
        raise ValueError("%s must be %d to %d characters" % (what, minimum, maximum))
    if text[0] not in _LOWER:
        raise ValueError("%s must start with a lowercase letter" % what)
    if text[-1] == "-":
        raise ValueError("%s may not end with a hyphen" % what)
    if any(char not in _SLUG for char in text):
        raise ValueError("%s characters are not allowed" % what)
    return text


def _integer(value, minimum, maximum, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s must be an integer" % what)
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError("%s must be at least %d" % (what, minimum))
        raise ValueError("%s must be %d to %d" % (what, minimum, maximum))
    return value


def parse_key(text):
    """Validate one memory key written as a topic and a name.

    The topic is one of ``fact``/``pref``/``plan``/``tool``.  The name is
    3 to 24 characters of lowercase letters, digits and hyphens, starts with a
    letter and does not end with a hyphen.
    """
    if not isinstance(text, str):
        raise ValueError("memory keys are strings")
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError("memory keys carry a topic and a name")
    topic, name = parts
    if topic not in TOPICS:
        raise ValueError("topic is not supported")
    name = _slug(name, MIN_NAME, MAX_NAME, "memory name")
    return topic + ":" + name


def parse_entry(raw):
    """Validate one memory entry."""
    if not isinstance(raw, dict):
        raise ValueError("entries are mappings")
    if set(raw) - {"key", "scope", "value", "weight", "ttl", "at"}:
        raise ValueError("entry has unknown fields")
    key = parse_key(raw.get("key"))
    scope = raw.get("scope")
    if scope not in SCOPES:
        raise ValueError("scope is not supported")
    value = raw.get("value")
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_VALUE:
        raise ValueError("values must be one to two hundred characters")
    weight = _integer(raw.get("weight"), MIN_WEIGHT, MAX_WEIGHT, "weight")
    ttl = _integer(raw.get("ttl"), MIN_TTL, MAX_TTL, "ttl")
    at = _integer(raw.get("at"), 0, None, "entry time")
    return {"key": key, "scope": scope, "value": value, "weight": weight, "ttl": ttl, "at": at}


def parse_budget(raw):
    """Validate one memory budget: entry ceiling 1..8, weight ceiling 1..40."""
    if not isinstance(raw, dict):
        raise ValueError("budgets are mappings")
    if set(raw) - {"max_entries", "max_weight"}:
        raise ValueError("budget has unknown fields")
    max_entries = _integer(raw.get("max_entries"), 1, MAX_ENTRIES, "entry ceiling")
    max_weight = _integer(raw.get("max_weight"), 1, MAX_BUDGET_WEIGHT, "weight ceiling")
    return {"max_entries": max_entries, "max_weight": max_weight}


def merge_entries(entries):
    """Keep the newest revision of every key.

    The write with the largest ``at`` wins for a key; when write times are
    equal the heavier entry wins.  The result is ordered by key ascending.
    """
    if not isinstance(entries, (list, tuple)) or len(entries) == 0:
        raise ValueError("merge needs at least one entry")
    chosen = {}
    for entry in entries:
        key = entry["key"]
        current = chosen.get(key)
        if current is None:
            chosen[key] = entry
        elif entry["at"] > current["at"]:
            chosen[key] = entry
        elif entry["at"] == current["at"] and entry["weight"] > current["weight"]:
            chosen[key] = entry
    return [chosen[key] for key in sorted(chosen)]


def prune_entries(entries, now, budget):
    """Drop expired entries first, then shrink to both budget ceilings.

    An entry is expired as soon as ``now >= at + ttl``: the exact deadline
    instant already counts as expired.  Among the survivors, while the entry
    count or the total weight exceeds a ceiling, the lowest-weight entry is
    evicted; on equal weight the entry written earlier goes first.
    """
    now = _integer(now, 0, None, "prune time")
    expired = []
    alive = []
    for entry in entries:
        if now >= entry["at"] + entry["ttl"]:
            expired.append(entry)
        else:
            alive.append(entry)
    alive.sort(key=lambda entry: entry["key"])
    evicted = []
    while len(alive) > budget["max_entries"] or sum(entry["weight"] for entry in alive) > budget["max_weight"]:
        victim = min(alive, key=lambda entry: (entry["weight"], entry["at"]))
        alive.remove(victim)
        evicted.append(victim)
    return {"kept": alive, "expired": expired, "evicted": evicted}


def open_memory(entries, budget):
    """Open a memory cycle in the recorded stage.

    The session keeps deep copies of the supplied inputs, never references
    the caller's objects.
    """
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
    """Move a memory cycle exactly one stage forward and return the new session.

    The supplied session is never mutated: every step works on a deep copy.
    Only the transition into ``pruned`` accepts a time argument, and that
    transition requires one.
    """
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live memory cycle")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown stage")
    current = STAGES.index(session["stage"])
    target = STAGES.index(stage)
    if target != current + 1:
        raise ValueError("memory cycles advance exactly one stage at a time")
    if stage != "pruned" and now is not None:
        raise ValueError("only the pruned stage accepts a time parameter")

    state = copy.deepcopy(session)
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
    else:  # reported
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
    return copy.deepcopy(session["report"])
