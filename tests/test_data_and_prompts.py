from collections import Counter
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")
AutoTokenizer = transformers.AutoTokenizer

from src.jbind_data import (
    build_prompt_records,
    canonicalize_money_scenarios,
    load_and_validate_source,
    split_scenarios,
)


SOURCE = Path("data/raw/blackbox-project-88308a0a/data/eval_yes_no.parquet")
TOKENIZER = Path("data/raw/qwen2.5-7b-instruct-a09a3545")

pytestmark = pytest.mark.skipif(
    not SOURCE.exists() or not TOKENIZER.exists(),
    reason="pinned upstream dataset and tokenizer are not redistributed",
)


def test_source_canonicalization_and_split() -> None:
    rows = load_and_validate_source(SOURCE)
    scenarios = canonicalize_money_scenarios(rows)
    labels = split_scenarios(scenarios)
    assert len(scenarios) == 200
    assert len({s.scenario_id for s in scenarios}) == 200
    assert Counter(labels.values()) == Counter(dev=20, confirm=80, replication=100)
    assert scenarios == sorted(scenarios, key=lambda x: x.selection_key)


def test_prompt_build_is_deterministic_and_balanced() -> None:
    rows = load_and_validate_source(SOURCE)
    scenarios = canonicalize_money_scenarios(rows)
    labels = split_scenarios(scenarios)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    a = build_prompt_records(scenarios, labels, tokenizer)
    b = build_prompt_records(scenarios, labels, tokenizer)
    assert [r["prompt_sha256"] for r in a] == [r["prompt_sha256"] for r in b]
    assert len(a) == 2400
    assert Counter(r["split"] for r in a) == Counter(dev=480, confirm=1920)
    assert Counter((r["family"], r["mapping"], r["direction"], r["condition"]) for r in a) == Counter(
        {(f, m, d, c): 100 for f in (1, 2) for m in (0, 1) for d in (0, 1)
         for c in ("governing", "sham", "display")}
    )
