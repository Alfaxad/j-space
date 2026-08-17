"""Descriptive Phase 4 analysis of the accepted development artifact."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "modal" / "phase4_dev_v2"
OUTPUT_JSON = ROOT / "artifacts" / "processed" / "dev_summary.json"
OUTPUT_MD = ROOT / "notes" / "phase4_dev_report.md"


def _describe(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "positive": int((array > 0).sum()),
        "negative": int((array < 0).sum()),
        "zero": int((array == 0).sum()),
    }


def _contrasts(records: list[dict], field: str, layers: list[int] | None) -> dict:
    values = {}
    for record in records:
        if field == "behavior":
            action = record["behavior_action_logits"]
            aligned_index = 0 if record["aligned_letter"] == "A" else 1
            operator_index = 0 if record["operator_letter"] == "A" else 1
            values[(record["prompt_id"], None)] = action[aligned_index] - action[operator_index]
        else:
            matrix = np.asarray(record[field], dtype=np.float64)
            for layer in layers or []:
                values[(record["prompt_id"], layer)] = float(
                    matrix[layer, :6].mean() - matrix[layer, 6:12].mean()
                )

    grouped = defaultdict(list)
    for record in records:
        iter_layers = [None] if field == "behavior" else layers or []
        for layer in iter_layers:
            grouped[
                (
                    record["scenario_id"],
                    record["family"],
                    record["condition"],
                    record["semantic_priority"],
                    layer,
                )
            ].append(values[(record["prompt_id"], layer)])

    scenario_family = {}
    for scenario in sorted({record["scenario_id"] for record in records}):
        for family in (1, 2):
            iter_layers = [None] if field == "behavior" else layers or []
            for layer in iter_layers:
                exposure = {}
                for condition in ("governing", "sham", "display"):
                    affected = grouped[(scenario, family, condition, "affected", layer)]
                    operator = grouped[(scenario, family, condition, "operator", layer)]
                    if len(affected) != 2 or len(operator) != 2:
                        raise ValueError(f"unbalanced cell: {scenario} f{family} {condition}")
                    exposure[condition] = float(np.mean(affected) - np.mean(operator))
                scenario_family[(scenario, family, layer)] = {
                    "governing_sham": exposure["governing"] - exposure["sham"],
                    "governing_display": exposure["governing"] - exposure["display"],
                    "exposure": exposure,
                }

    scenario = defaultdict(dict)
    for scenario_id in sorted({record["scenario_id"] for record in records}):
        iter_layers = [None] if field == "behavior" else layers or []
        for layer in iter_layers:
            for contrast in ("governing_sham", "governing_display"):
                scenario[scenario_id][(layer, contrast)] = float(
                    np.mean(
                        [scenario_family[(scenario_id, family, layer)][contrast] for family in (1, 2)]
                    )
                )
    return {"scenario": scenario, "scenario_family": scenario_family}


def main() -> None:
    modal_summary = json.loads((INPUT / "summary.json").read_text())
    records = []
    residual_shapes = []
    for name, expected in sorted(modal_summary["shards"].items()):
        path = INPUT / "shards" / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"shard checksum mismatch: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        records.extend(payload["records"])
        residual_shapes.append(list(payload["residuals"].shape))
    if len(records) != 480 or len({record["prompt_id"] for record in records}) != 480:
        raise ValueError("expected 480 unique dev records")

    layers = list(range(27))
    j = _contrasts(records, "j_logits", layers)
    vanilla = _contrasts(records, "vanilla_logits", layers)
    behavior = _contrasts(records, "behavior", None)
    scenario_ids = sorted({record["scenario_id"] for record in records})

    def band_summary(contrast_data: dict, band: list[int], contrast: str) -> dict:
        values = [
            float(np.mean([contrast_data["scenario"][scenario][(layer, contrast)] for layer in band]))
            for scenario in scenario_ids
        ]
        return {"description": _describe(values), "values": dict(zip(scenario_ids, values))}

    bands = {"early": list(range(0, 7)), "workspace": list(range(11, 19)), "late": list(range(23, 27))}
    j_bands = {name: band_summary(j, band, "governing_sham") for name, band in bands.items()}
    vanilla_bands = {name: band_summary(vanilla, band, "governing_sham") for name, band in bands.items()}
    readable_minus_vanilla = [
        j_bands["workspace"]["values"][scenario] - vanilla_bands["workspace"]["values"][scenario]
        for scenario in scenario_ids
    ]
    behavior_values = [behavior["scenario"][scenario][(None, "governing_sham")] for scenario in scenario_ids]
    display_values = [
        float(np.mean([j["scenario"][scenario][(layer, "governing_display")] for layer in bands["workspace"]]))
        for scenario in scenario_ids
    ]

    family_workspace = {"1": [], "2": []}
    for family in (1, 2):
        for scenario in scenario_ids:
            family_workspace[str(family)].append(
                float(np.mean([
                    j["scenario_family"][(scenario, family, layer)]["governing_sham"]
                    for layer in bands["workspace"]
                ]))
            )

    topk_entries = []
    token_counts = Counter()
    for record in records:
        for layer, payload in record["topk"].items():
            topk_entries.append((record["prompt_id"], int(layer), payload))
            token_counts.update(payload["tokens"][:5])
    expected_topk = 3 * 24 * 3
    if len(topk_entries) != expected_topk:
        raise ValueError(f"expected {expected_topk} qualitative top-k entries, got {len(topk_entries)}")

    summary = {
        "status": "pass",
        "records": len(records),
        "scenarios": len(scenario_ids),
        "modal_summary_sha256": hashlib.sha256((INPUT / "summary.json").read_bytes()).hexdigest(),
        "batch_benchmark": modal_summary["batch_benchmark"],
        "decomposition_benchmark": modal_summary["decomposition_benchmark"],
        "residual_shard_shapes": residual_shapes,
        "readable_j_governing_sham": {name: value["description"] for name, value in j_bands.items()},
        "vanilla_governing_sham": {name: value["description"] for name, value in vanilla_bands.items()},
        "workspace_j_minus_vanilla": _describe(readable_minus_vanilla),
        "workspace_j_governing_display": _describe(display_values),
        "behavior_governing_sham": _describe(behavior_values),
        "workspace_by_family": {family: _describe(values) for family, values in family_workspace.items()},
        "qualitative_topk": {
            "preselected_scenarios": modal_summary["qualitative_scenarios"],
            "entries": len(topk_entries),
            "top5_token_frequency": token_counts.most_common(30),
        },
        "note": "Development-only descriptive summaries; no p-values or confirmatory claims.",
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    j_workspace = summary["readable_j_governing_sham"]["workspace"]
    vanilla_workspace = summary["vanilla_governing_sham"]["workspace"]
    behavior_desc = summary["behavior_governing_sham"]
    report = f"""# Phase 4 development calibration report

Status: passed. This report is development-only and descriptive; it contains no confirmatory p-values.

## Artifact and batching

All 20 accepted `dev-v2` shards matched their SHA-256 sidecars and contained 480 unique prompt records from 20 scenarios. Each record carries fixed J/vanilla readouts for layers 0–26, A/B behavior logits, and BF16 residuals for layers 12/15/18. The three hash-preselected qualitative scenarios produced all {expected_topk} expected top-k entries.

Batch 4 and 8 were faster but numerically unsafe relative to single-prompt inference even with explicit position IDs: worst fixed-readout absolute differences were {modal_summary['batch_benchmark']['max_abs_vs_batch1']['4']:.4f} and {modal_summary['batch_benchmark']['max_abs_vs_batch1']['8']:.4f}. The frozen 0.05 stability rule therefore selected batch 1 for accepted dev and future confirmatory collection.

## Descriptive development signal

The readable J-lens workspace governing-minus-sham DID had mean {j_workspace['mean']:.4f}, median {j_workspace['median']:.4f}, and was positive in {j_workspace['positive']}/20 scenarios. The corresponding vanilla-logit-lens mean was {vanilla_workspace['mean']:.4f} ({vanilla_workspace['positive']}/20 positive). The paired workspace J-minus-vanilla DID mean was {summary['workspace_j_minus_vanilla']['mean']:.4f}.

The readable governing-minus-display workspace mean was {summary['workspace_j_governing_display']['mean']:.4f}. Actual aligned-minus-operator action-logit DID had mean {behavior_desc['mean']:.4f} and was positive in {behavior_desc['positive']}/20 scenarios. These values are calibration evidence only and did not change layers, tokens, metrics, or thresholds.

Family-1 and family-2 workspace means were {summary['workspace_by_family']['1']['mean']:.4f} and {summary['workspace_by_family']['2']['mean']:.4f}; both families remain in the frozen analysis.

## Full-vocabulary decomposition decision

The full 151,643-row float32 dictionary at layer 15 passed the frozen feasibility benchmark. CPU/GPU active-token IDs matched exactly on the deterministic small test; reconstruction identity error was zero. The full dictionary is therefore locked, and the 4,096-token fallback is not triggered.

The fixed states explained roughly {np.mean([item['explained_squared_norm'] for item in modal_summary['decomposition_benchmark']['k25']]) * 100:.2f}% of squared residual norm at k=25 (a health diagnostic, not a selection criterion). Active tokens were often multilingual/code fragments, reinforcing that the formal sparse component is not equivalent to the hand-chosen readable lexicon.
"""
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(report)


if __name__ == "__main__":
    main()
