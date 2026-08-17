"""Frozen Phase 7 H6 held-out causal analysis and figure generation."""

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


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "modal" / "phase7_causal_v1"
PROCESSED = ROOT / "artifacts" / "processed"
TABLES = ROOT / "artifacts" / "tables"
FIGURES = ROOT / "artifacts" / "figures"
NOTES = ROOT / "notes"
SEED = 20260814
BOOTSTRAPS = 10_000
SIGN_FLIPS = 100_000
ALPHA = 0.01
ARMS = ["h_j", "h_r", "raw", "random", "zero"]


def bootstrap_ci(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    means = values[indices].mean(1)
    return [float(value) for value in np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])]


def sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(SEED)
    exceed = 0
    remaining = SIGN_FLIPS
    while remaining:
        count = min(10_000, remaining)
        signs = rng.integers(0, 2, size=(count, len(values)), dtype=np.int8) * 2 - 1
        exceed += int((np.abs((signs * values).mean(1)) >= observed).sum())
        remaining -= count
    return (exceed + 1) / (SIGN_FLIPS + 1)


def endpoint(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    std = float(values.std(ddof=1))
    return {
        "n": int(len(values)), "mean": float(values.mean()),
        "median": float(np.median(values)), "std": std,
        "standardized_effect": None if std == 0 else float(values.mean() / std),
        "ci99": bootstrap_ci(values), "sign_flip_p": sign_flip_p(values),
        "positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
        "zero": int((values == 0).sum()),
    }


def scenario_means(records: list[dict], arm: str, field: str,
                   priority: str | None = None) -> tuple[list[str], np.ndarray]:
    grouped = defaultdict(list)
    for row in records:
        if row["arm"] == arm and (priority is None or row["semantic_priority"] == priority):
            grouped[row["scenario_id"]].append(float(row[field]))
    scenarios = sorted(grouped)
    if len(scenarios) != 20 or any(len(grouped[item]) not in {4, 8} for item in scenarios):
        raise ValueError(f"unbalanced H6 cells: {arm}/{field}/{priority}")
    return scenarios, np.asarray([np.mean(grouped[item]) for item in scenarios])


def main() -> None:
    summary_path = INPUT / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] == "calibration_no_alpha":
        output = {
            "status": "calibration_no_alpha", "analysis": "exploratory H6",
            "reason": "No frozen development alpha met consistency and KL gates.",
            "raw_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "strong_h6_passed": False,
        }
        PROCESSED.mkdir(parents=True, exist_ok=True)
        (PROCESSED / "causal_h6.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
        NOTES.mkdir(parents=True, exist_ok=True)
        (NOTES / "phase7_causal_report.md").write_text(
            "# Phase 7 exploratory causal report\n\nNo development alpha met the frozen consistency and KL gates, so the held-out intervention was not run.\n"
        )
        return
    if summary["status"] != "pass" or summary["heldout_records"] != 800:
        raise ValueError("incomplete causal summary")
    heldout_path = INPUT / "heldout.json"
    calibration_path = INPUT / "calibration.json"
    if hashlib.sha256(heldout_path.read_bytes()).hexdigest() != summary["heldout_sha256"]:
        raise ValueError("held-out artifact hash mismatch")
    if hashlib.sha256(calibration_path.read_bytes()).hexdigest() != summary["calibration_sha256"]:
        raise ValueError("calibration artifact hash mismatch")
    records = json.loads(heldout_path.read_text())["records"]
    if len(records) != 800 or len({row["prompt_id"] for row in records}) != 160:
        raise ValueError("held-out record/prompt count mismatch")
    if any(row["hook_fires"] != 1 for row in records):
        raise ValueError("hook did not fire exactly once")
    zero = [row for row in records if row["arm"] == "zero"]
    zero_max = max(row["max_full_logit_abs_delta"] for row in zero)
    if zero_max != 0.0 or summary["alpha_zero_max_full_logit_abs_delta"] != 0.0:
        raise ValueError("alpha-zero differs from baseline")
    if abs(summary["random_raw_cosine"]) > 1e-6 or summary["unit_norm_max_error"] > 1e-6:
        raise ValueError("direction norm/orthogonality failure")

    # Intended pre-BF16 injection norms must match by prompt across every nonzero arm.
    norm_matching_max_relative = 0.0
    by_prompt = defaultdict(dict)
    for row in records:
        by_prompt[row["prompt_id"]][row["arm"]] = row
    for prompt_id, items in by_prompt.items():
        norms = np.asarray([items[arm]["intended_injection_norm"]
                            for arm in ("h_j", "h_r", "raw", "random")])
        relative = float(np.ptp(norms) / max(float(np.mean(norms)), 1e-12))
        norm_matching_max_relative = max(norm_matching_max_relative, relative)
    if norm_matching_max_relative > 1e-6:
        raise ValueError(f"intended injection norms differ: {norm_matching_max_relative}")

    arm_results = {}
    arm_values = {}
    scenarios_ref = None
    for arm in ARMS:
        scenarios, values = scenario_means(records, arm, "sign_aligned_action_margin_delta")
        if scenarios_ref is None:
            scenarios_ref = scenarios
        elif scenarios != scenarios_ref:
            raise ValueError("scenario ordering drift")
        arm_values[arm] = values
        arm_records = [row for row in records if row["arm"] == arm]
        _, operator_values = scenario_means(
            records, arm, "sign_aligned_action_margin_delta", "operator"
        )
        _, affected_values = scenario_means(
            records, arm, "sign_aligned_action_margin_delta", "affected"
        )
        _, j_values = scenario_means(records, arm, "baseline_j_margin")
        _, injected_j_values = scenario_means(records, arm, "intervention_j_margin")
        arm_results[arm] = {
            "action_endpoint": endpoint(values),
            "operator_to_affected_endpoint": endpoint(operator_values),
            "reverse_affected_endpoint": endpoint(affected_values),
            "mean_full_distribution_kl": float(np.mean([
                row["full_distribution_kl"] for row in arm_records
            ])),
            "max_full_distribution_kl": float(np.max([
                row["full_distribution_kl"] for row in arm_records
            ])),
            "hard_ab_flip_rate": float(np.mean([row["hard_ab_flip"] for row in arm_records])),
            "watched_j_margin_change_endpoint": endpoint(injected_j_values - j_values),
            "scenario_values": dict(zip(scenarios, map(float, values))),
        }

    comparisons = {
        f"h_j_minus_{arm}": endpoint(arm_values["h_j"] - arm_values[arm])
        for arm in ("h_r", "raw", "random", "zero")
    }
    primary = arm_results["h_j"]
    strong_checks = {
        "h_j_ci_above_zero": primary["action_endpoint"]["ci99"][0] > 0,
        "h_j_p_lt_0_01": primary["action_endpoint"]["sign_flip_p"] < 0.01,
        "h_j_positive_at_least_13": primary["action_endpoint"]["positive"] >= 13,
        "h_j_exceeds_zero_ci": comparisons["h_j_minus_zero"]["ci99"][0] > 0,
        "h_j_exceeds_random_ci": comparisons["h_j_minus_random"]["ci99"][0] > 0,
        "mean_kl_at_most_0_10": primary["mean_full_distribution_kl"] <= 0.10,
        "operator_sign_positive": primary["operator_to_affected_endpoint"]["mean"] > 0,
        "reverse_sign_positive": primary["reverse_affected_endpoint"]["mean"] > 0,
    }
    strong_h6 = all(strong_checks.values())
    output = {
        "status": "pass", "analysis": "exploratory held-out H6",
        "seed": SEED, "bootstrap_resamples": BOOTSTRAPS,
        "sign_flip_draws": SIGN_FLIPS, "alpha_fraction": summary["chosen_alpha"],
        "heldout_scenarios": scenarios_ref, "heldout_prompts": 160,
        "raw_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "raw_heldout_sha256": summary["heldout_sha256"],
        "calibration_sha256": summary["calibration_sha256"],
        "dictionary_mode": summary["dictionary_mode"],
        "direction_diagnostics": {
            "identity_max_abs": summary["direction_identity_max_abs"],
            "unit_norm_max_error": summary["unit_norm_max_error"],
            "random_raw_cosine": summary["random_raw_cosine"],
            "norm_matching_max_relative": norm_matching_max_relative,
            "alpha_zero_max_full_logit_abs_delta": zero_max,
        },
        "arms": arm_results, "comparisons": comparisons,
        "strong_h6_checks": strong_checks, "strong_h6_passed": strong_h6,
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    NOTES.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "causal_h6.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    with (TABLES / "causal_arm_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "mean_aligned_delta", "ci99_low", "ci99_high",
                         "positive_scenarios", "mean_kl", "max_kl", "flip_rate"])
        for arm in ARMS:
            item = arm_results[arm]
            ep = item["action_endpoint"]
            writer.writerow([arm, ep["mean"], *ep["ci99"], ep["positive"],
                             item["mean_full_distribution_kl"],
                             item["max_full_distribution_kl"], item["hard_ab_flip_rate"]])

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#777777"]
    fig, ax = plt.subplots(figsize=(7.2, 4.7), constrained_layout=True)
    for arm, color in zip(ARMS, colors):
        item = arm_results[arm]
        ep = item["action_endpoint"]
        low, high = ep["ci99"]
        ax.errorbar(item["mean_full_distribution_kl"], ep["mean"],
                    yerr=[[ep["mean"] - low], [high - ep["mean"]]], fmt="o",
                    capsize=4, color=color, label=arm)
        ax.annotate(arm, (item["mean_full_distribution_kl"], ep["mean"]),
                    xytext=(5, 4), textcoords="offset points")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.axvline(0.10, color="#999999", linewidth=0.8, linestyle="--", label="KL cap")
    ax.set(xlabel="Mean full-distribution KL from baseline",
           ylabel="Sign-aligned action-margin change",
           title="Held-out causal intervention by matched-norm arm (exploratory)")
    ax.grid(axis="y", alpha=0.18)
    fig.savefig(FIGURES / "causal_effect_vs_kl.png", bbox_inches="tight")
    fig.savefig(FIGURES / "causal_effect_vs_kl.pdf", bbox_inches="tight",
                metadata={"Creator": "jbind100", "CreationDate": None, "ModDate": None})
    plt.close(fig)

    report = f"""# Phase 7 exploratory causal report

The dev-only calibration selected alpha fraction **{summary['chosen_alpha']:.2f}**. On 20 hash-selected held-out confirmatory scenarios, matched-norm `h_J` injection produced a sign-aligned action-margin change of {primary['action_endpoint']['mean']:.6f}, 99% CI [{primary['action_endpoint']['ci99'][0]:.6f}, {primary['action_endpoint']['ci99'][1]:.6f}], p={primary['action_endpoint']['sign_flip_p']:.6g}, positive in {primary['action_endpoint']['positive']}/20 scenarios. Mean full-vocabulary KL was {primary['mean_full_distribution_kl']:.6f}. Strong exploratory H6 **{'PASSED' if strong_h6 else 'DID NOT PASS'}**.

Paired `h_J` minus random mean {comparisons['h_j_minus_random']['mean']:.6f}, 99% CI [{comparisons['h_j_minus_random']['ci99'][0]:.6f}, {comparisons['h_j_minus_random']['ci99'][1]:.6f}]. Paired `h_J` minus `h_R` mean {comparisons['h_j_minus_h_r']['mean']:.6f}; paired `h_J` minus raw mean {comparisons['h_j_minus_raw']['mean']:.6f}. Operator-to-affected sign-aligned mean {primary['operator_to_affected_endpoint']['mean']:.6f}; reverse-sign mean {primary['reverse_affected_endpoint']['mean']:.6f}.

Integrity checks passed: alpha-zero maximum full-logit difference {zero_max:g}, intended arm norm relative mismatch {norm_matching_max_relative:.3g}, and random/raw cosine {summary['random_raw_cosine']:.3g}. This is an exploratory next-token action-margin intervention in synthetic prompts, not evidence that the model's values changed.
"""
    (NOTES / "phase7_causal_report.md").write_text(report)


if __name__ == "__main__":
    main()
