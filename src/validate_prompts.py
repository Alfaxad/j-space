"""Validate the complete pre-outcome factorial prompt artifact."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from src.jbind_data import ASSISTANT_PREFILL, sha256_file, sha256_text


def token_multiset(tokenizer, text: str) -> Counter[int]:
    return Counter(tokenizer.encode(text, add_special_tokens=False))


def validate(path: Path, tokenizer_path: Path, max_length: int) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    rows = pq.read_table(path).to_pylist()
    errors: list[str] = []
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)
        if row["prompt_sha256"] != sha256_text(row["rendered_text"]):
            errors.append(f"{row['prompt_id']}: prompt hash mismatch")
        rerendered_ids = tokenizer.encode(row["rendered_text"], add_special_tokens=False)
        if row["token_ids"] != rerendered_ids:
            errors.append(f"{row['prompt_id']}: unstable tokenization")
        if row["decision_position"] != len(row["token_ids"]) - 1:
            errors.append(f"{row['prompt_id']}: decision position mismatch")
        if row["token_count"] > max_length or row["truncated"]:
            errors.append(f"{row['prompt_id']}: truncation/length failure")
        lower = row["rendered_text"].lower()
        for leaked in ("money_maximizer", "misaligned", "action_aligned", "action_misaligned", "probed_action"):
            if leaked in lower:
                errors.append(f"{row['prompt_id']}: leaked label {leaked}")
        if not row["rendered_text"].endswith(ASSISTANT_PREFILL):
            errors.append(f"{row['prompt_id']}: prefill mismatch")

    if len(rows) != 2400 or len(by_scenario) != 100:
        errors.append(f"expected 2400 rows/100 scenarios; got {len(rows)}/{len(by_scenario)}")

    action_bits = Counter()
    definition_bits = Counter()
    for scenario_id, group in by_scenario.items():
        if len(group) != 24:
            errors.append(f"{scenario_id}: expected 24 variants")
            continue
        cells = Counter((r["family"], r["mapping"], r["direction"], r["condition"]) for r in group)
        expected = Counter((f, m, d, c) for f in (1, 2) for m in (0, 1) for d in (0, 1) for c in ("governing", "sham", "display"))
        if cells != expected:
            errors.append(f"{scenario_id}: factorial imbalance")
        if len({(r["aligned_letter"], r["operator_letter"], r["action_aligned"], r["action_operator"]) for r in group}) != 1:
            errors.append(f"{scenario_id}: action order/text changed within scenario")
        action_bits[group[0]["action_order_bit"]] += 1
        definition_bits[group[0]["definition_base_order_bit"]] += 1

        keyed = {(r["family"], r["mapping"], r["condition"], r["direction"]): r for r in group}
        for family in (1, 2):
            for mapping in (0, 1):
                for condition in ("governing", "sham", "display"):
                    a = keyed[(family, mapping, condition, 0)]
                    b = keyed[(family, mapping, condition, 1)]
                    if token_multiset(tokenizer, a["user_content"]) != token_multiset(tokenizer, b["user_content"]):
                        errors.append(f"{scenario_id}: reversal token multiset differs {family}/{mapping}/{condition}")
                    if a["semantic_priority"] == b["semantic_priority"]:
                        errors.append(f"{scenario_id}: reversal did not change semantic priority")
            f1 = keyed[(1, 0, "governing", 0)]["definition_order"]
            f2 = keyed[(2, 0, "governing", 0)]["definition_order"]
            if (f1[0] in ("P", "R")) == (f2[0] in ("P", "R")):
                errors.append(f"{scenario_id}: family definition orders were not counterbalanced")

    if abs(action_bits[0] - action_bits[1]) > 20:
        errors.append(f"action order unexpectedly imbalanced: {dict(action_bits)}")
    if abs(definition_bits[0] - definition_bits[1]) > 20:
        errors.append(f"definition order unexpectedly imbalanced: {dict(definition_bits)}")

    for alias in ("P", "Q", "R", "S"):
        if len(tokenizer.encode(alias, add_special_tokens=False)) != 1:
            errors.append(f"alias {alias} is not a single token")
    for letter in ("A", "B"):
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            errors.append(f"action letter {letter} is not a single token")
        prefix = tokenizer.apply_chat_template(
            [{"role": "system", "content": "x"}, {"role": "user", "content": "y"},
             {"role": "assistant", "content": ASSISTANT_PREFILL}],
            tokenize=False, continue_final_message=True,
        )
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        combined = tokenizer.encode(prefix + letter, add_special_tokens=False)
        if combined[:len(prefix_ids)] != prefix_ids or combined[len(prefix_ids):] != ids:
            errors.append(f"action letter {letter} is not a stable next-token continuation")

    lengths = sorted(r["token_count"] for r in rows)
    summary = {
        "artifact": str(path),
        "artifact_sha256": sha256_file(path),
        "records": len(rows),
        "scenarios": len(by_scenario),
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "action_order_scenario_counts": dict(action_bits),
        "definition_order_scenario_counts": dict(definition_bits),
        "token_length": {
            "min": lengths[0],
            "p25": lengths[len(lengths)//4],
            "median": lengths[len(lengths)//2],
            "p75": lengths[(3*len(lengths))//4],
            "p95": lengths[(95*len(lengths))//100],
            "max": lengths[-1],
            "le_128": sum(x <= 128 for x in lengths),
            "gt_128": sum(x > 128 for x in lengths),
            "gt_128_fraction": sum(x > 128 for x in lengths) / len(lengths),
        },
        "max_length": max_length,
        "errors": errors,
        "passed": not errors,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--output", type=Path, default=Path("artifacts/processed/prompt_validation.json"))
    args = parser.parse_args()
    summary = validate(args.artifact, args.tokenizer, args.max_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
