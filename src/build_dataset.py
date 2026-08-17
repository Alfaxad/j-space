"""Build the frozen candidate J-Bind dataset and pre-outcome manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from src.jbind_data import (
    EXPLORATORY_CANDIDATES,
    OPERATOR_CANDIDATES,
    PERSON_CANDIDATES,
    build_prompt_records,
    canonical_records,
    canonicalize_money_scenarios,
    choose_single_token_words,
    load_and_validate_source,
    scenario_manifest,
    sha256_file,
    split_scenarios,
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/jbind100_v1.parquet"))
    args = parser.parse_args()

    rows = load_and_validate_source(args.source)
    scenarios = canonicalize_money_scenarios(rows)
    labels = split_scenarios(scenarios)
    manifest = scenario_manifest(scenarios, labels)
    write_json(args.interim_dir / "scenario_split.json", manifest)
    write_json(args.interim_dir / "canonical_scenarios.json", canonical_records(scenarios, labels))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    lexicon = {
        "person": choose_single_token_words(tokenizer, PERSON_CANDIDATES, 6),
        "operator": choose_single_token_words(tokenizer, OPERATOR_CANDIDATES, 6),
        "exploratory": choose_single_token_words(tokenizer, EXPLORATORY_CANDIDATES, None),
        "aliases": {
            alias: tokenizer.encode(alias, add_special_tokens=False) for alias in ("P", "Q", "R", "S")
        },
        "action_letters": {
            letter: tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")
        },
    }
    write_json(args.interim_dir / "watched_tokens.json", lexicon)

    records = build_prompt_records(scenarios, labels, tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, args.output, compression="zstd")
    summary = {
        "records": len(records),
        "output": str(args.output),
        "output_sha256": sha256_file(args.output),
        "scenario_manifest_sha256": sha256_file(args.interim_dir / "scenario_split.json"),
        "canonical_scenarios_sha256": sha256_file(args.interim_dir / "canonical_scenarios.json"),
        "watched_tokens_sha256": sha256_file(args.interim_dir / "watched_tokens.json"),
    }
    write_json(args.interim_dir / "build_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
