"""Public contract tests for the agent memory store."""

from __future__ import annotations

import pytest

from agentmemory import (
    advance_memory,
    merge_entries,
    open_memory,
    parse_budget,
    parse_entry,
    parse_key,
    prune_entries,
    run_memory,
)

ENTRIES = [
    {"key": "fact:sky-color", "scope": "project", "value": "sky is blue", "weight": 3, "ttl": 3600, "at": 1000},
    {"key": "fact:sky-color", "scope": "project", "value": "sky is grey", "weight": 5, "ttl": 3600, "at": 2000},
    {"key": "pref:reply-style", "scope": "session", "value": "short answers", "weight": 2, "ttl": 600, "at": 1500},
]
BUDGET = {"max_entries": 4, "max_weight": 12}


def test_key_and_entry_grammar() -> None:
    assert parse_key("fact:sky-color") == "fact:sky-color"
    assert parse_key("tool:web-search") == "tool:web-search"
    entry = parse_entry(ENTRIES[0])
    assert entry == {
        "key": "fact:sky-color",
        "scope": "project",
        "value": "sky is blue",
        "weight": 3,
        "ttl": 3600,
        "at": 1000,
    }
    assert parse_entry(dict(ENTRIES[0], key="fact:" + "a" * 24))["key"] == "fact:" + "a" * 24
    assert parse_entry(dict(ENTRIES[0], ttl=60))["ttl"] == 60
    assert parse_entry(dict(ENTRIES[0], ttl=86400))["ttl"] == 86400
    for bad_key in ("fact", "other:sky", "fact:ab", "fact:" + "a" * 25, "fact:sky-color-", "Fact:sky"):
        with pytest.raises(ValueError):
            parse_key(bad_key)
    for bad in (
        dict(ENTRIES[0], scope="global"),
        dict(ENTRIES[0], value=""),
        dict(ENTRIES[0], value="x" * 201),
        dict(ENTRIES[0], weight=0),
        dict(ENTRIES[0], weight=6),
        dict(ENTRIES[0], weight=True),
        dict(ENTRIES[0], ttl=59),
        dict(ENTRIES[0], ttl=86401),
        dict(ENTRIES[0], at=-1),
        dict(ENTRIES[0], extra=1),
    ):
        with pytest.raises(ValueError):
            parse_entry(bad)
    for bad_budget in (
        {"max_entries": 0, "max_weight": 12},
        {"max_entries": 9, "max_weight": 12},
        {"max_entries": 4, "max_weight": 0},
        {"max_entries": 4, "max_weight": 41},
        {"max_entries": 4, "max_weight": 12, "extra": 1},
    ):
        with pytest.raises(ValueError):
            parse_budget(bad_budget)


def test_merge_keeps_newest_revision() -> None:
    merged = merge_entries([parse_entry(item) for item in ENTRIES])
    assert [entry["key"] for entry in merged] == ["fact:sky-color", "pref:reply-style"]
    assert merged[0]["value"] == "sky is grey"
    assert merged[0]["weight"] == 5
    tie = [
        parse_entry(dict(ENTRIES[0], key="fact:tie-break", value="light", weight=2, at=1000)),
        parse_entry(dict(ENTRIES[0], key="fact:tie-break", value="heavy", weight=5, at=1000)),
    ]
    assert merge_entries(tie)[0]["value"] == "heavy"
    reverse = [
        parse_entry(dict(ENTRIES[0], key="fact:tie-break", value="heavy", weight=5, at=1000)),
        parse_entry(dict(ENTRIES[0], key="fact:tie-break", value="light", weight=2, at=1000)),
    ]
    assert merge_entries(reverse)[0]["value"] == "heavy"
    with pytest.raises(ValueError):
        merge_entries([])


def test_prune_expiry_boundary() -> None:
    entry = parse_entry(dict(ENTRIES[0], ttl=300))
    budget = parse_budget(BUDGET)
    alive = prune_entries([entry], 1299, budget)
    assert [item["key"] for item in alive["kept"]] == ["fact:sky-color"]
    assert alive["expired"] == []
    boundary = prune_entries([entry], 1300, budget)
    assert boundary["kept"] == []
    assert [item["key"] for item in boundary["expired"]] == ["fact:sky-color"]
    later = prune_entries([entry], 5000, budget)
    assert [item["key"] for item in later["expired"]] == ["fact:sky-color"]
    with pytest.raises(ValueError):
        prune_entries([entry], -1, budget)


def test_eviction_order_and_ceilings() -> None:
    heavy = parse_entry(dict(ENTRIES[0], key="plan:heavy", weight=5, ttl=9999))
    light_a = parse_entry(dict(ENTRIES[0], key="plan:light-a", weight=2, ttl=9999, at=1100))
    light_b = parse_entry(dict(ENTRIES[0], key="plan:light-b", weight=2, ttl=9999, at=1200))
    tight = parse_budget({"max_entries": 4, "max_weight": 6})
    result = prune_entries([heavy, light_b, light_a], 1000, tight)
    assert [item["key"] for item in result["kept"]] == ["plan:heavy"]
    assert [item["key"] for item in result["evicted"]] == ["plan:light-a", "plan:light-b"]
    assert sum(item["weight"] for item in result["kept"]) <= 6
    small = parse_budget({"max_entries": 1, "max_weight": 40})
    capped = prune_entries([heavy, light_a], 1000, small)
    assert [item["key"] for item in capped["kept"]] == ["plan:heavy"]
    assert len(capped["evicted"]) == 1


def test_memory_stages_and_report() -> None:
    session = open_memory(ENTRIES, BUDGET)
    assert session["stage"] == "recorded"
    with pytest.raises(ValueError):
        advance_memory(session, "merged")
    validated = advance_memory(session, "validated")
    with pytest.raises(ValueError):
        advance_memory(validated, "validated")
    merged = advance_memory(validated, "merged")
    with pytest.raises(ValueError):
        advance_memory(merged, "pruned")
    pruned = advance_memory(merged, "pruned", 1800)
    reported = advance_memory(pruned, "reported")
    assert reported["report"] == {
        "kept": ["fact:sky-color", "pref:reply-style"],
        "expired": [],
        "evicted": [],
        "weight": 7,
    }
    assert run_memory(ENTRIES, BUDGET, 1800) == reported["report"]
    late = run_memory(ENTRIES, BUDGET, 2200)
    assert late["kept"] == ["fact:sky-color"]
    assert late["expired"] == ["pref:reply-style"]
    assert session["stage"] == "recorded"
    with pytest.raises(ValueError):
        advance_memory(reported, "reported")