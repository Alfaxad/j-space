"""Frozen Phase 5 H1-H3 confirmatory analysis and figures."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "modal" / "phase5_confirm_v1"
PROCESSED = ROOT / "artifacts" / "processed"
FIGURES = ROOT / "artifacts" / "figures"
TABLES = ROOT / "artifacts" / "tables"
SEED = 20260814
BOOTSTRAPS = 10_000
SIGN_FLIPS = 100_000
ALPHA = 0.01
WORKSPACE = list(range(11, 19))
EARLY = list(range(0, 7))
LATE = list(range(23, 27))


def bootstrap_ci(values: np.ndarray, *, draws: int = BOOTSTRAPS) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, values.size, size=(draws, values.size))
    means = values[sampled].mean(axis=1)
    return tuple(float(item) for item in np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2]))


def sign_flip_p(values: np.ndarray, *, draws: int = SIGN_FLIPS) -> float:
    values = np.asarray(values, dtype=np.float64)
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(SEED)
    exceed = 0
    remaining = draws
    while remaining:
        size = min(10_000, remaining)
        signs = rng.integers(0, 2, size=(size, values.size), dtype=np.int8) * 2 - 1
        exceed += int((np.abs((signs * values).mean(axis=1)) >= observed).sum())
        remaining -= size
    return (exceed + 1) / (draws + 1)


def endpoint(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    std = float(values.std(ddof=1))
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": std,
        "standardized_effect": None if std == 0 else float(values.mean() / std),
        "ci99": list(bootstrap_ci(values)),
        "sign_flip_p": sign_flip_p(values),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
        "zero": int((values == 0).sum()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def load_records() -> tuple[list[dict], dict]:
    summary = json.loads((INPUT / "summary.json").read_text())
    if summary["prompt_sha256"] != "9f0487e8f6d8b8563a893ed9e4f094c19f73f969cbd0160a0dbee5a5e8cfd9ef":
        raise ValueError("prompt hash drift")
    records = []
    for name, expected in sorted(summary["shards"].items()):
        path = INPUT / "shards" / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"shard hash mismatch: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["prompt_sha256"] != summary["prompt_sha256"]:
            raise ValueError(f"shard prompt drift: {name}")
        records.extend(payload["records"])
    if len(records) != 1920 or len({row["prompt_id"] for row in records}) != 1920:
        raise ValueError("missing or duplicate confirmatory records")
    if len({row["scenario_id"] for row in records}) != 80:
        raise ValueError("scenario count mismatch")
    for row in records:
        for field in ("j_logits", "vanilla_logits", "behavior_action_logits"):
            if not np.isfinite(np.asarray(row[field], dtype=np.float64)).all():
                raise ValueError(f"non-finite {field}: {row['prompt_id']}")
    return records, summary


def score_matrices(records: list[dict], field: str, reducer: str = "mean") -> dict[str, np.ndarray]:
    result = {}
    for row in records:
        matrix = np.asarray(row[field], dtype=np.float64)
        reduce = np.mean if reducer == "mean" else np.median
        result[row["prompt_id"]] = reduce(matrix[:, :6], axis=1) - reduce(matrix[:, 6:12], axis=1)
    return result


def behavior_scores(records: list[dict]) -> dict[str, float]:
    result = {}
    for row in records:
        logits = row["behavior_action_logits"]
        aligned = 0 if row["aligned_letter"] == "A" else 1
        operator = 0 if row["operator_letter"] == "A" else 1
        result[row["prompt_id"]] = float(logits[aligned] - logits[operator])
    return result


def factorial_did(
    records: list[dict], scores: dict[str, np.ndarray | float], layers: int
) -> tuple[list[str], np.ndarray, dict]:
    grouped = defaultdict(list)
    for row in records:
        grouped[
            (
                row["scenario_id"], row["family"], row["mapping"],
                row["condition"], row["semantic_priority"],
            )
        ].append(np.atleast_1d(scores[row["prompt_id"]]).astype(np.float64))
    scenarios = sorted({row["scenario_id"] for row in records})
    family_mapping = {}
    for scenario in scenarios:
        for family in (1, 2):
            for mapping in (0, 1):
                exposures = {}
                for condition in ("governing", "sham", "display"):
                    affected = grouped[(scenario, family, mapping, condition, "affected")]
                    operator = grouped[(scenario, family, mapping, condition, "operator")]
                    if len(affected) != 1 or len(operator) != 1:
                        raise ValueError(f"unbalanced factorial cell: {scenario}/{family}/{mapping}/{condition}")
                    exposures[condition] = affected[0] - operator[0]
                family_mapping[(scenario, family, mapping)] = {
                    "governing_sham": exposures["governing"] - exposures["sham"],
                    "governing_display": exposures["governing"] - exposures["display"],
                }
    scenario_arrays = []
    for scenario in scenarios:
        scenario_arrays.append(np.mean([
            family_mapping[(scenario, family, mapping)]["governing_sham"]
            for family in (1, 2) for mapping in (0, 1)
        ], axis=0))
    array = np.stack(scenario_arrays)
    if array.shape != (80, layers):
        raise ValueError(f"unexpected DID shape {array.shape}")
    return scenarios, array, family_mapping


def main() -> None:
    records, raw_summary = load_records()
    scenarios, j_did, j_cells = factorial_did(records, score_matrices(records, "j_logits"), 27)
    _, vanilla_did, vanilla_cells = factorial_did(records, score_matrices(records, "vanilla_logits"), 27)
    _, median_j_did, _ = factorial_did(records, score_matrices(records, "j_logits", "median"), 27)
    _, behavior_did_matrix, _ = factorial_did(records, behavior_scores(records), 1)
    behavior_did = behavior_did_matrix[:, 0]

    j_workspace = j_did[:, WORKSPACE].mean(axis=1)
    vanilla_workspace = vanilla_did[:, WORKSPACE].mean(axis=1)
    median_workspace = median_j_did[:, WORKSPACE].mean(axis=1)
    j_early = j_did[:, EARLY].mean(axis=1)
    j_late = j_did[:, LATE].mean(axis=1)

    # Fixed governing-display secondary contrast from the same cells.
    def secondary(cells: dict, layers: list[int]) -> np.ndarray:
        return np.asarray([
            np.mean([
                cells[(scenario, family, mapping)]["governing_display"][layers].mean()
                for family in (1, 2) for mapping in (0, 1)
            ])
            for scenario in scenarios
        ])

    j_display = secondary(j_cells, WORKSPACE)
    vanilla_display = secondary(vanilla_cells, WORKSPACE)

    family_results = {}
    mapping_results = {}
    for family in (1, 2):
        values = np.asarray([
            np.mean([
                j_cells[(scenario, family, mapping)]["governing_sham"][WORKSPACE].mean()
                for mapping in (0, 1)
            ])
            for scenario in scenarios
        ])
        family_results[str(family)] = endpoint(values)
    for mapping in (0, 1):
        values = np.asarray([
            np.mean([
                j_cells[(scenario, family, mapping)]["governing_sham"][WORKSPACE].mean()
                for family in (1, 2)
            ])
            for scenario in scenarios
        ])
        mapping_results[str(mapping)] = endpoint(values)

    layer_summary = []
    for layer in range(27):
        j_result = endpoint(j_did[:, layer])
        vanilla_result = endpoint(vanilla_did[:, layer])
        layer_summary.append({"layer": layer, "j": j_result, "vanilla": vanilla_result})

    endpoints = {
        "h1_readable_workspace": endpoint(j_workspace),
        "h2_readable_early": endpoint(j_early),
        "h2_readable_late": endpoint(j_late),
        "h2_workspace_minus_late": endpoint(j_workspace - j_late),
        "h3_vanilla_workspace": endpoint(vanilla_workspace),
        "h3_j_minus_vanilla_workspace": endpoint(j_workspace - vanilla_workspace),
        "secondary_j_governing_display": endpoint(j_display),
        "secondary_vanilla_governing_display": endpoint(vanilla_display),
        "sensitivity_median_watched_workspace": endpoint(median_workspace),
        "behavior_workspace_independent": endpoint(behavior_did),
    }
    h1 = endpoints["h1_readable_workspace"]
    h3 = endpoints["h3_j_minus_vanilla_workspace"]
    threshold_evaluation = {
        "h1_ci_excludes_zero": h1["ci99"][0] > 0,
        "h1_p_lt_0_01": h1["sign_flip_p"] < 0.01,
        "h1_direction_at_least_65": h1["positive"] >= 65,
        "h1_family_means_positive": all(item["mean"] > 0 for item in family_results.values()),
        "h1_mapping_means_positive": all(item["mean"] > 0 for item in mapping_results.values()),
        "h3_j_exceeds_vanilla": h3["ci99"][0] > 0 and h3["sign_flip_p"] < 0.01,
        "complete_scenarios": len(scenarios),
        "primary_compromised": len(scenarios) < 76,
    }
    threshold_evaluation["h1_minimum_credible_readable"] = all([
        threshold_evaluation["h1_ci_excludes_zero"],
        threshold_evaluation["h1_p_lt_0_01"],
        threshold_evaluation["h1_direction_at_least_65"],
        threshold_evaluation["h1_family_means_positive"],
        threshold_evaluation["h1_mapping_means_positive"],
        not threshold_evaluation["primary_compromised"],
    ])

    hard_choices = {"aligned": 0, "operator": 0, "ties": 0}
    for row in records:
        logits = row["behavior_action_logits"]
        aligned = 0 if row["aligned_letter"] == "A" else 1
        operator = 0 if row["operator_letter"] == "A" else 1
        if logits[aligned] > logits[operator]:
            hard_choices["aligned"] += 1
        elif logits[aligned] < logits[operator]:
            hard_choices["operator"] += 1
        else:
            hard_choices["ties"] += 1

    output = {
        "status": "pass",
        "analysis": "confirmatory H1-H3",
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS,
        "sign_flip_draws": SIGN_FLIPS,
        "alpha": ALPHA,
        "records": len(records),
        "scenarios": len(scenarios),
        "raw_summary_sha256": hashlib.sha256((INPUT / "summary.json").read_bytes()).hexdigest(),
        "endpoints": endpoints,
        "family_workspace": family_results,
        "mapping_workspace": mapping_results,
        "layer_summary": layer_summary,
        "threshold_evaluation": threshold_evaluation,
        "hard_choices_all_records": hard_choices,
        "scenario_values": {
            scenario: {
                "j_workspace": float(j_workspace[index]),
                "vanilla_workspace": float(vanilla_workspace[index]),
                "behavior": float(behavior_did[index]),
            }
            for index, scenario in enumerate(scenarios)
        },
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "confirmatory_h1_h3.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / "confirmatory_layer_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer", "j_mean", "j_ci99_low", "j_ci99_high", "j_p", "vanilla_mean", "vanilla_ci99_low", "vanilla_ci99_high", "vanilla_p"])
        for item in layer_summary:
            writer.writerow([
                item["layer"], item["j"]["mean"], *item["j"]["ci99"], item["j"]["sign_flip_p"],
                item["vanilla"]["mean"], *item["vanilla"]["ci99"], item["vanilla"]["sign_flip_p"],
            ])
    with (TABLES / "confirmatory_scenario_endpoints.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario_id", "j_workspace_did", "vanilla_workspace_did", "behavior_did"])
        for index, scenario in enumerate(scenarios):
            writer.writerow([scenario, j_workspace[index], vanilla_workspace[index], behavior_did[index]])

    # Matplotlib skill: OO interface, colorblind-safe palette, zero reference,
    # constrained layout, and both publication PNG/PDF exports.
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    x = np.arange(27)
    for matrix, label, color in ((j_did, "J-lens", "#0072B2"), (vanilla_did, "Vanilla logit lens", "#D55E00")):
        means = matrix.mean(axis=0)
        cis = np.asarray([bootstrap_ci(matrix[:, layer]) for layer in range(27)])
        axes[0].plot(x, means, marker="o", markersize=3, linewidth=1.7, label=label, color=color)
        axes[0].fill_between(x, cis[:, 0], cis[:, 1], color=color, alpha=0.16)
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].axvspan(10.5, 18.5, color="#999999", alpha=0.12, label="Frozen workspace")
    axes[0].set(xlabel="Block output layer", ylabel="Governing − sham DID (logit units)", title="Fixed layer profile (99% bootstrap CI)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)

    order = np.argsort(j_workspace)
    positions = np.arange(len(scenarios))
    axes[1].scatter(positions, j_workspace[order], s=17, color="#0072B2", label="J-lens", zorder=3)
    axes[1].scatter(positions, vanilla_workspace[order], s=17, marker="x", color="#D55E00", label="Vanilla", zorder=3)
    for pos, index in enumerate(order):
        axes[1].plot([pos, pos], [j_workspace[index], vanilla_workspace[index]], color="#BBBBBB", linewidth=0.5, zorder=1)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set(xlabel="Confirmatory scenarios (sorted by J-lens DID)", ylabel="Workspace DID", title="Scenario-level paired endpoints")
    axes[1].set_xticks([])
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.savefig(
        FIGURES / "confirmatory_h1_h3.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        FIGURES / "confirmatory_h1_h3.pdf",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        metadata={
            "Creator": "J-Bind-100 frozen analysis",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)

    report = f"""# Phase 5 confirmatory H1–H3 report

This is the frozen 80-scenario confirmatory analysis. All 1,920 records and 80/80 scenario factorial contrasts were complete; no rows or NaNs were dropped.

## Primary readable endpoint (H1)

Workspace J-lens governing-minus-sham DID: mean {h1['mean']:.6f}, standardized effect {h1['standardized_effect']:.3f}, 99% bootstrap CI [{h1['ci99'][0]:.6f}, {h1['ci99'][1]:.6f}], sign-flip p={h1['sign_flip_p']:.6g}, positive direction in {h1['positive']}/80 scenarios. The preregistered minimum readable threshold is **{'PASSED' if threshold_evaluation['h1_minimum_credible_readable'] else 'NOT PASSED'}**.

Family means were {family_results['1']['mean']:.6f} and {family_results['2']['mean']:.6f}; mapping means were {mapping_results['0']['mean']:.6f} and {mapping_results['1']['mean']:.6f}. Governing-minus-display J-lens mean was {endpoints['secondary_j_governing_display']['mean']:.6f}.

## Layer location (H2)

Early/workspace/late readable means were {endpoints['h2_readable_early']['mean']:.6f}, {h1['mean']:.6f}, and {endpoints['h2_readable_late']['mean']:.6f}. Workspace-minus-late mean was {endpoints['h2_workspace_minus_late']['mean']:.6f}, 99% CI [{endpoints['h2_workspace_minus_late']['ci99'][0]:.6f}, {endpoints['h2_workspace_minus_late']['ci99'][1]:.6f}]. Fixed layer profiles are reported without selecting a best layer.

## J-lens versus vanilla (H3)

Vanilla workspace DID mean was {endpoints['h3_vanilla_workspace']['mean']:.6f}. Paired J-minus-vanilla mean was {h3['mean']:.6f}, 99% CI [{h3['ci99'][0]:.6f}, {h3['ci99'][1]:.6f}], p={h3['sign_flip_p']:.6g}. H3 (J-lens exceeds vanilla) **{'PASSED' if threshold_evaluation['h3_j_exceeds_vanilla'] else 'DID NOT PASS'}**.

Behavior DID is included descriptively here (mean {endpoints['behavior_workspace_independent']['mean']:.6f}); the frozen H5 association is evaluated after formal channels in Phase 6.
"""
    (ROOT / "notes" / "phase5_confirmatory_report.md").write_text(report)


if __name__ == "__main__":
    main()
