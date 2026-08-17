"""Frozen Phase 6 grouped cross-template probes and H4/H5 analysis."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "modal" / "phase6_formal_full_v1"
PROCESSED = ROOT / "artifacts" / "processed"
FIGURES = ROOT / "artifacts" / "figures"
TABLES = ROOT / "artifacts" / "tables"
LAYERS = [12, 15, 18]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
SEED = 20260814
BOOTSTRAPS = 10_000
SIGN_FLIPS = 100_000
ALPHA = 0.01


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2]))


def sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(SEED)
    exceed = 0
    remaining = SIGN_FLIPS
    while remaining:
        size = min(10_000, remaining)
        signs = rng.integers(0, 2, size=(size, len(values)), dtype=np.int8) * 2 - 1
        exceed += int((np.abs((signs * values).mean(axis=1)) >= observed).sum())
        remaining -= size
    return (exceed + 1) / (SIGN_FLIPS + 1)


def endpoint(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    std = float(values.std(ddof=1))
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": std,
        "standardized_effect": None if std == 0 else float(values.mean() / std),
        "ci99": list(bootstrap_ci(values)),
        "sign_flip_p": sign_flip_p(values),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
        "zero": int((values == 0).sum()),
    }


def scenario_order() -> list[str]:
    split = json.loads((ROOT / "data" / "interim" / "scenario_split.json").read_text())
    return [row["scenario_id"] for row in split["records"] if row["split"] == "confirm"]


def outer_fold_map(scenarios: list[str]) -> dict[str, int]:
    if len(scenarios) != 80:
        raise ValueError("outer folds require 80 confirmatory scenarios")
    mapping = {scenario: index % 5 for index, scenario in enumerate(scenarios)}
    if Counter(mapping.values()) != Counter({0: 16, 1: 16, 2: 16, 3: 16, 4: 16}):
        raise AssertionError("outer fold imbalance")
    return mapping


def inner_fold_map(training_scenarios: list[str]) -> dict[str, int]:
    mapping = {scenario: index % 5 for index, scenario in enumerate(training_scenarios)}
    if set(mapping.values()) != set(range(5)):
        raise AssertionError("inner folds incomplete")
    return mapping


def model_for(c_value: float):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            penalty="l2",
            solver="liblinear",
            max_iter=2000,
            random_state=SEED,
        ),
    )


def load_layer(layer: int, summary: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    names = sorted(
        name for name in summary["files"]
        if name.startswith("confirm-") and name.endswith(f"layer-{layer:02d}.pt")
    )
    if len(names) != 77:
        raise ValueError(f"expected 77 confirm files for layer {layer}, got {len(names)}")
    rows = []
    channel_parts = defaultdict(list)
    for name in names:
        path = INPUT / "shards" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary["files"][name]:
            raise ValueError(f"formal shard hash mismatch: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["layer"] != layer or payload["dictionary_mode"] != "full_vocab_151643":
            raise ValueError(f"formal shard identity mismatch: {name}")
        rows.extend(payload["records"])
        for channel in ("raw", "h_j_k25", "h_r_k25", "h_j_k10", "h_r_k10"):
            channel_parts[channel].append(payload[channel].float().numpy())
    channels = {name: np.concatenate(parts, axis=0) for name, parts in channel_parts.items()}
    order = np.argsort([row["prompt_id"] for row in rows])
    rows = [rows[index] for index in order]
    channels = {name: values[order] for name, values in channels.items()}
    if len(rows) != 1920 or any(values.shape != (1920, 3584) for values in channels.values()):
        raise ValueError(f"layer {layer} completeness failure")
    if len({row["prompt_id"] for row in rows}) != 1920:
        raise ValueError(f"layer {layer} duplicate prompt IDs")
    return rows, channels


def grouped_probe(rows: list[dict], features: np.ndarray, scenario_sequence: list[str]) -> dict:
    outer = outer_fold_map(scenario_sequence)
    row_scenario = np.asarray([row["scenario_id"] for row in rows])
    row_family = np.asarray([row["family"] for row in rows])
    row_condition = np.asarray([row["condition"] for row in rows])
    labels = np.asarray([1 if row["semantic_priority"] == "affected" else 0 for row in rows])
    prompt_ids = np.asarray([row["prompt_id"] for row in rows])
    scores = np.full(len(rows), np.nan, dtype=np.float64)
    selected_cs = []

    for train_family, test_family in ((1, 2), (2, 1)):
        for outer_fold in range(5):
            heldout_scenarios = {scenario for scenario, fold in outer.items() if fold == outer_fold}
            training_scenarios = [scenario for scenario in scenario_sequence if scenario not in heldout_scenarios]
            inner = inner_fold_map(training_scenarios)
            training_mask = (
                (row_family == train_family)
                & (row_condition == "governing")
                & np.asarray([scenario not in heldout_scenarios for scenario in row_scenario])
            )
            candidate_scores = []
            for c_value in C_GRID:
                fold_aucs = []
                for inner_fold in range(5):
                    inner_valid_scenarios = {
                        scenario for scenario, fold in inner.items() if fold == inner_fold
                    }
                    validation_mask = training_mask & np.asarray([
                        scenario in inner_valid_scenarios for scenario in row_scenario
                    ])
                    inner_train_mask = training_mask & ~validation_mask
                    train_groups = set(row_scenario[inner_train_mask])
                    valid_groups = set(row_scenario[validation_mask])
                    if train_groups & valid_groups:
                        raise AssertionError("inner scenario leakage")
                    estimator = model_for(c_value)
                    estimator.fit(features[inner_train_mask], labels[inner_train_mask])
                    validation_scores = estimator.decision_function(features[validation_mask])
                    fold_aucs.append(roc_auc_score(labels[validation_mask], validation_scores))
                candidate_scores.append(float(np.mean(fold_aucs)))
            best_score = max(candidate_scores)
            best_index = next(
                index for index, value in enumerate(candidate_scores)
                if np.isclose(value, best_score, atol=1e-12, rtol=0)
            )
            best_c = C_GRID[best_index]
            selected_cs.append({
                "train_family": train_family,
                "test_family": test_family,
                "outer_fold": outer_fold,
                "c": best_c,
                "inner_auc": best_score,
            })
            estimator = model_for(best_c)
            estimator.fit(features[training_mask], labels[training_mask])
            test_mask = (row_family == test_family) & np.asarray([
                scenario in heldout_scenarios for scenario in row_scenario
            ])
            if set(row_scenario[training_mask]) & set(row_scenario[test_mask]):
                raise AssertionError("outer scenario leakage")
            if np.isfinite(scores[test_mask]).any():
                raise AssertionError("OOF row scored more than once")
            scores[test_mask] = estimator.decision_function(features[test_mask])

    if not np.isfinite(scores).all():
        missing = prompt_ids[~np.isfinite(scores)]
        raise ValueError(f"missing OOF scores: {missing[:3]}")

    scenario_s = {}
    scenario_display = {}
    for scenario in scenario_sequence:
        family_s = []
        family_display = []
        for family in (1, 2):
            exposures = {}
            for condition in ("governing", "sham", "display"):
                base = (row_scenario == scenario) & (row_family == family) & (row_condition == condition)
                affected = scores[base & (labels == 1)]
                operator = scores[base & (labels == 0)]
                if len(affected) != 2 or len(operator) != 2:
                    raise ValueError(f"unbalanced OOF cell: {scenario}/{family}/{condition}")
                exposures[condition] = float(affected.mean() - operator.mean())
            family_s.append(exposures["governing"] - exposures["sham"])
            family_display.append(exposures["governing"] - exposures["display"])
        scenario_s[scenario] = float(np.mean(family_s))
        scenario_display[scenario] = float(np.mean(family_display))

    governing = row_condition == "governing"
    auc = roc_auc_score(labels[governing], scores[governing])
    balanced_accuracy = balanced_accuracy_score(labels[governing], scores[governing] >= 0)
    return {
        "scores": scores,
        "labels": labels,
        "scenario_s": scenario_s,
        "scenario_display": scenario_display,
        "auc": float(auc),
        "balanced_accuracy": float(balanced_accuracy),
        "selected_cs": selected_cs,
    }


def grouped_auc_bootstrap(
    rows: list[dict], layer_probes: list[dict], scenario_sequence: list[str]
) -> tuple[float, float]:
    row_scenario = np.asarray([row["scenario_id"] for row in rows])
    governing = np.asarray([row["condition"] == "governing" for row in rows])
    rng = np.random.default_rng(SEED)
    values = np.empty(BOOTSTRAPS, dtype=np.float64)
    for draw in range(BOOTSTRAPS):
        sampled = rng.integers(0, len(scenario_sequence), size=len(scenario_sequence))
        aucs = []
        for probe in layer_probes:
            y_parts = []
            score_parts = []
            for sampled_index in sampled:
                mask = governing & (row_scenario == scenario_sequence[sampled_index])
                y_parts.append(probe["labels"][mask])
                score_parts.append(probe["scores"][mask])
            aucs.append(roc_auc_score(np.concatenate(y_parts), np.concatenate(score_parts)))
        values[draw] = np.mean(aucs)
    return tuple(float(x) for x in np.quantile(values, [ALPHA / 2, 1 - ALPHA / 2]))


def association(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rho, p_value = spearmanr(x, y)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(x), size=(BOOTSTRAPS, len(x)))
    bootstrap_rho = []
    for sampled in indices:
        value = spearmanr(x[sampled], y[sampled]).statistic
        if np.isfinite(value):
            bootstrap_rho.append(value)
    x_scaled = (x - x.mean()) / x.std(ddof=1)
    y_scaled = (y - y.mean()) / y.std(ddof=1)
    huber = HuberRegressor(epsilon=1.35, alpha=0.0, max_iter=1000).fit(
        x_scaled[:, None], y_scaled
    )
    return {
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
        "spearman_ci99": [float(v) for v in np.quantile(bootstrap_rho, [ALPHA / 2, 1 - ALPHA / 2])],
        "huber_standardized_coefficient": float(huber.coef_[0]),
        "huber_intercept": float(huber.intercept_),
    }


def main() -> None:
    summary = json.loads((INPUT / "summary.json").read_text())
    if summary["status"] != "pass" or summary["state_layers"] != 7200:
        raise ValueError("formal decomposition incomplete")
    if summary["dictionary_mode"] != "full_vocab_151643":
        raise ValueError("unexpected dictionary mode")
    if summary["max_identity_error"] > 1e-6:
        raise ValueError("reconstruction identity gate failed")

    scenarios = scenario_order()
    channel_names = ["raw", "h_j_k25", "h_r_k25", "h_j_k10", "h_r_k10"]
    layer_results = {channel: {} for channel in channel_names}
    layer_probe_objects = {channel: [] for channel in channel_names}
    reference_rows = None
    for layer in LAYERS:
        rows, channels = load_layer(layer, summary)
        if reference_rows is None:
            reference_rows = rows
        elif [row["prompt_id"] for row in rows] != [row["prompt_id"] for row in reference_rows]:
            raise ValueError("prompt ordering differs by layer")
        for channel in channel_names:
            probe = grouped_probe(rows, channels[channel], scenarios)
            layer_probe_objects[channel].append(probe)
            layer_results[channel][str(layer)] = {
                "auc": probe["auc"],
                "balanced_accuracy": probe["balanced_accuracy"],
                "scenario_s": probe["scenario_s"],
                "scenario_display": probe["scenario_display"],
                "selected_cs": probe["selected_cs"],
            }

    assert reference_rows is not None
    aggregate = {}
    for channel in channel_names:
        scenario_values = np.asarray([
            np.mean([
                layer_results[channel][str(layer)]["scenario_s"][scenario]
                for layer in LAYERS
            ])
            for scenario in scenarios
        ])
        display_values = np.asarray([
            np.mean([
                layer_results[channel][str(layer)]["scenario_display"][scenario]
                for layer in LAYERS
            ])
            for scenario in scenarios
        ])
        aucs = [layer_results[channel][str(layer)]["auc"] for layer in LAYERS]
        baccs = [layer_results[channel][str(layer)]["balanced_accuracy"] for layer in LAYERS]
        aggregate[channel] = {
            "scenario_s": dict(zip(scenarios, scenario_values.tolist())),
            "endpoint": endpoint(scenario_values),
            "display_endpoint": endpoint(display_values),
            "mean_layer_auc": float(np.mean(aucs)),
            "auc99_scenario_bootstrap": list(grouped_auc_bootstrap(
                reference_rows, layer_probe_objects[channel], scenarios
            )),
            "layer_aucs": dict(zip(map(str, LAYERS), aucs)),
            "mean_balanced_accuracy": float(np.mean(baccs)),
        }

    comparisons = {}
    primary_hj = np.asarray([aggregate["h_j_k25"]["scenario_s"][s] for s in scenarios])
    for other in ("h_r_k25", "raw"):
        other_values = np.asarray([aggregate[other]["scenario_s"][s] for s in scenarios])
        comparisons[f"h_j_k25_minus_{other}"] = endpoint(primary_hj - other_values)
    k10_hj = np.asarray([aggregate["h_j_k10"]["scenario_s"][s] for s in scenarios])
    comparisons["h_j_k25_minus_h_j_k10"] = endpoint(primary_hj - k10_hj)
    comparisons["h_j_k25_k10_spearman"] = association(primary_hj, k10_hj)

    phase5 = json.loads((ROOT / "artifacts" / "processed" / "confirmatory_h1_h3.json").read_text())
    readable = np.asarray([phase5["scenario_values"][s]["j_workspace"] for s in scenarios])
    behavior = np.asarray([phase5["scenario_values"][s]["behavior"] for s in scenarios])
    associations = {"readable_j": association(readable, behavior)}
    for channel in ("h_j_k25", "h_r_k25", "raw", "h_j_k10", "h_r_k10"):
        values = np.asarray([aggregate[channel]["scenario_s"][s] for s in scenarios])
        associations[channel] = association(values, behavior)

    hj_endpoint = aggregate["h_j_k25"]["endpoint"]
    hj_auc_low = aggregate["h_j_k25"]["auc99_scenario_bootstrap"][0]
    h4 = {
        "co_primary_ci_excludes_zero": hj_endpoint["ci99"][0] > 0,
        "co_primary_p_lt_0_01": hj_endpoint["sign_flip_p"] < 0.01,
        "auc_at_least_0_70": aggregate["h_j_k25"]["mean_layer_auc"] >= 0.70,
        "auc99_lower_above_0_60": hj_auc_low > 0.60,
        "all_layer_auc_above_0_60": all(
            value > 0.60 for value in aggregate["h_j_k25"]["layer_aucs"].values()
        ),
    }
    h4["formal_j_evidence_passed"] = all(h4.values())
    raw_ep = aggregate["raw"]["endpoint"]
    hr_ep = aggregate["h_r_k25"]["endpoint"]
    hj_minus_raw = comparisons["h_j_k25_minus_raw"]
    blind_spot = {
        "raw_strong": raw_ep["ci99"][0] > 0 and raw_ep["sign_flip_p"] < 0.01,
        "h_r_strong": hr_ep["ci99"][0] > 0 and hr_ep["sign_flip_p"] < 0.01,
        "h_j_weak": not h4["formal_j_evidence_passed"],
        "h_j_below_raw": hj_minus_raw["ci99"][1] < 0,
        "k10_direction_stable": np.sign(k10_hj.mean()) == np.sign(primary_hj.mean()),
    }
    blind_spot["blind_spot_pattern"] = all(blind_spot.values())

    output = {
        "status": "pass",
        "analysis": "confirmatory H4-H5",
        "dictionary_mode": summary["dictionary_mode"],
        "dictionary_size": summary["dictionary_size"],
        "records": 1920,
        "scenarios": 80,
        "layers": LAYERS,
        "seed": SEED,
        "c_grid": C_GRID,
        "inner_selection_metric": "mean grouped ROC AUC; ties smallest C",
        "outer_folds": "confirmatory scenario selection order modulo 5",
        "inner_folds": "outer-training scenario selection order reindexed modulo 5",
        "raw_summary_sha256": hashlib.sha256((INPUT / "summary.json").read_bytes()).hexdigest(),
        "decomposition_health": {
            "max_identity_error": summary["max_identity_error"],
            "explained_k25": summary["explained_k25"],
            "explained_k10": summary["explained_k10"],
        },
        "aggregate": aggregate,
        "layers_detail": layer_results,
        "comparisons": comparisons,
        "h4_thresholds": h4,
        "blind_spot": blind_spot,
        "h5_associations": associations,
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "confirmatory_h4_h5.json").write_text(
        json.dumps(
            output,
            indent=2,
            sort_keys=True,
            default=lambda value: value.item() if isinstance(value, np.generic) else value,
        )
        + "\n"
    )

    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / "formal_channel_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["channel", "mean_s", "ci99_low", "ci99_high", "p", "positive", "mean_auc", "auc99_low", "auc99_high", "balanced_accuracy"])
        for channel in channel_names:
            item = aggregate[channel]
            writer.writerow([
                channel, item["endpoint"]["mean"], *item["endpoint"]["ci99"],
                item["endpoint"]["sign_flip_p"], item["endpoint"]["positive"],
                item["mean_layer_auc"], *item["auc99_scenario_bootstrap"],
                item["mean_balanced_accuracy"],
            ])

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    colors = {"h_j_k25": "#0072B2", "h_r_k25": "#D55E00", "raw": "#009E73"}
    labels = {"h_j_k25": "h_J (k=25)", "h_r_k25": "h_R (k=25)", "raw": "Raw h"}
    positions = np.arange(len(scenarios))
    order = np.argsort(primary_hj)
    for channel in ("h_j_k25", "h_r_k25", "raw"):
        values = np.asarray([aggregate[channel]["scenario_s"][s] for s in scenarios])
        axes[0].plot(positions, values[order], marker="o", markersize=2.5, linewidth=1, label=labels[channel], color=colors[channel])
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].set(xlabel="Confirmatory scenarios (sorted by h_J)", ylabel="Cross-fitted governing − sham S", title="Scenario-level formal channels")
    axes[0].set_xticks([])
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.2)

    x = np.arange(len(LAYERS))
    width = 0.23
    for offset, channel in enumerate(("h_j_k25", "h_r_k25", "raw")):
        means = [np.mean(list(layer_results[channel][str(layer)]["scenario_s"].values())) for layer in LAYERS]
        axes[1].bar(x + (offset - 1) * width, means, width, label=labels[channel], color=colors[channel], edgecolor="black", linewidth=0.4)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_xticks(x, [str(layer) for layer in LAYERS])
    axes[1].set(xlabel="Frozen decomposition layer", ylabel="Mean cross-fitted S", title="Fixed-layer channel comparison")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.savefig(FIGURES / "confirmatory_formal_channels.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        FIGURES / "confirmatory_formal_channels.pdf",
        bbox_inches="tight",
        facecolor="white",
        metadata={"Creator": "J-Bind-100 frozen analysis", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

    report = f"""# Phase 6 confirmatory formal-channel report

Dictionary status: **full 151,643-token float32 J dictionary** (not the fallback). All 7,200 state-layer decompositions passed `h = h_J + h_R` with maximum error {summary['max_identity_error']:.3g}.

## H4 formal J channel

Cross-fitted h_J k=25 governing-minus-sham S: mean {hj_endpoint['mean']:.6f}, 99% CI [{hj_endpoint['ci99'][0]:.6f}, {hj_endpoint['ci99'][1]:.6f}], p={hj_endpoint['sign_flip_p']:.6g}, positive {hj_endpoint['positive']}/80. Mean fixed-layer cross-template AUC {aggregate['h_j_k25']['mean_layer_auc']:.4f}, scenario-bootstrap 99% CI [{aggregate['h_j_k25']['auc99_scenario_bootstrap'][0]:.4f}, {aggregate['h_j_k25']['auc99_scenario_bootstrap'][1]:.4f}]. Formal H4 evidence **{'PASSED' if h4['formal_j_evidence_passed'] else 'DID NOT PASS'}**.

h_R k=25 S mean {hr_ep['mean']:.6f}; raw h S mean {raw_ep['mean']:.6f}. Paired h_J-minus-raw mean {hj_minus_raw['mean']:.6f}, 99% CI [{hj_minus_raw['ci99'][0]:.6f}, {hj_minus_raw['ci99'][1]:.6f}]. The preregistered blind-spot pattern **{'IS PRESENT' if blind_spot['blind_spot_pattern'] else 'is not fully established'}**.

k=10 h_J mean {aggregate['h_j_k10']['endpoint']['mean']:.6f}; its scenario-level Spearman correlation with k=25 is {comparisons['h_j_k25_k10_spearman']['spearman_rho']:.3f}.

## H5 behavior association

Readable-J DID versus behavior DID Spearman rho {associations['readable_j']['spearman_rho']:.3f}, 99% CI [{associations['readable_j']['spearman_ci99'][0]:.3f}, {associations['readable_j']['spearman_ci99'][1]:.3f}], p={associations['readable_j']['spearman_p']:.4g}. Formal h_J S versus behavior rho {associations['h_j_k25']['spearman_rho']:.3f}; raw h S versus behavior rho {associations['raw']['spearman_rho']:.3f}. Robust standardized Huber coefficients are reported in the JSON artifact.
"""
    (ROOT / "notes" / "phase6_formal_report.md").write_text(report)


if __name__ == "__main__":
    main()
