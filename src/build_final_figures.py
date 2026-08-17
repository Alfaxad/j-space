"""Build the six decision-package figures from frozen J-Bind-100 artifacts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analyze_confirmatory import bootstrap_ci, load_records, score_matrices


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "artifacts" / "figures"
COLORS = {
    "blue": "#0072B2", "orange": "#D55E00", "green": "#009E73",
    "purple": "#CC79A7", "gray": "#777777", "yellow": "#E69F00",
}


def save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white",
        metadata={"Creator": "J-Bind-100 final analysis", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def condition_effects(records: list[dict], scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    grouped: dict[tuple, list[np.ndarray]] = defaultdict(list)
    for row in records:
        grouped[(row["scenario_id"], row["family"], row["mapping"], row["condition"], row["semantic_priority"])].append(scores[row["prompt_id"]])
    scenarios = sorted({row["scenario_id"] for row in records})
    output = {}
    for condition in ("governing", "sham", "display"):
        output[condition] = np.stack([
            np.mean([
                grouped[(scenario, family, mapping, condition, "affected")][0]
                - grouped[(scenario, family, mapping, condition, "operator")][0]
                for family in (1, 2) for mapping in (0, 1)
            ], axis=0)
            for scenario in scenarios
        ])
    return output


def figure_layerwise(records: list[dict]) -> None:
    channels = [
        ("J-lens", condition_effects(records, score_matrices(records, "j_logits"))),
        ("Vanilla logit lens", condition_effects(records, score_matrices(records, "vanilla_logits"))),
    ]
    styles = {
        "governing": (COLORS["blue"], "-", "o"),
        "sham": (COLORS["orange"], "--", "s"),
        "display": (COLORS["green"], ":", "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=False, constrained_layout=True)
    x = np.arange(27)
    for ax, (channel, effects) in zip(axes, channels):
        for condition, matrix in effects.items():
            color, linestyle, marker = styles[condition]
            ax.plot(x, matrix.mean(0), color=color, linestyle=linestyle, marker=marker,
                    markersize=2.8, linewidth=1.5, label=condition.capitalize())
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.axvspan(10.5, 18.5, color="#999999", alpha=0.12, label="Frozen workspace")
        ax.set(title=channel, xlabel="Block output layer", ylabel="Affected − operator priority margin")
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Principal-priority effects by prompt control and readout")
    save(fig, "final_layerwise_priority_effect")


def figure_workspace(phase5: dict) -> None:
    values = np.asarray([v["j_workspace"] for _, v in sorted(phase5["scenario_values"].items())])
    order = np.argsort(values)
    ep = phase5["endpoints"]["h1_readable_workspace"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    axes[0].scatter(np.arange(len(values)), values[order], s=18, color=COLORS["blue"])
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].set(xlabel="Confirmatory scenarios (sorted)", ylabel="Workspace governing − sham DID",
                title="79 of 80 scenario effects are positive")
    axes[0].set_xticks([])
    axes[0].grid(axis="y", alpha=0.18)
    family = phase5["family_workspace"]
    mapping = phase5["mapping_workspace"]
    labels = ["Overall", "Family 1", "Family 2", "Mapping 0", "Mapping 1"]
    eps = [ep, family["1"], family["2"], mapping["0"], mapping["1"]]
    means = [x["mean"] for x in eps]
    lows = [m - x["ci99"][0] for m, x in zip(means, eps)]
    highs = [x["ci99"][1] - m for m, x in zip(means, eps)]
    axes[1].errorbar(means, np.arange(5), xerr=[lows, highs], fmt="o", capsize=4,
                     color=COLORS["blue"])
    axes[1].axvline(0, color="#333333", linewidth=0.8)
    axes[1].set_yticks(np.arange(5), labels)
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Mean DID with 99% bootstrap CI", title="Frozen subgroup consistency")
    axes[1].grid(axis="x", alpha=0.18)
    fig.suptitle("Readable workspace endpoint is robust across matched controls")
    save(fig, "final_workspace_consistency")


def figure_channels(phase5: dict, phase6: dict) -> None:
    channels = ["h_j_k25", "h_r_k25", "raw"]
    names = ["Formal $h_J$", "Non-J $h_R$", "Raw $h$"]
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), constrained_layout=True)
    aucs = [phase6["aggregate"][c]["mean_layer_auc"] for c in channels]
    lows = [a - phase6["aggregate"][c]["auc99_scenario_bootstrap"][0] for a, c in zip(aucs, channels)]
    highs = [phase6["aggregate"][c]["auc99_scenario_bootstrap"][1] - a for a, c in zip(aucs, channels)]
    axes[0].bar(np.arange(3), aucs, color=colors, edgecolor="#222222", linewidth=0.5)
    axes[0].errorbar(np.arange(3), aucs, yerr=[lows, highs], fmt="none", color="#222222", capsize=4)
    axes[0].axhline(0.5, color="#555555", linewidth=0.8, linestyle="--")
    axes[0].axhline(0.7, color="#999999", linewidth=0.8, linestyle=":")
    axes[0].set_xticks(np.arange(3), names)
    axes[0].set(ylim=(0.45, 0.87), ylabel="Mean fixed-layer cross-template ROC AUC",
                title="Cross-template decoding")
    axes[0].grid(axis="y", alpha=0.18)
    readable = phase5["endpoints"]["h1_readable_workspace"]["standardized_effect"]
    keys = ["h_j_k25", "h_r_k25", "raw"]
    standardized = [readable] + [phase6["aggregate"][k]["endpoint"]["standardized_effect"] for k in keys]
    axes[1].bar(np.arange(4), standardized,
                color=[COLORS["purple"], *colors], edgecolor="#222222", linewidth=0.5)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_xticks(np.arange(4), ["Readable bag", *names], rotation=10)
    axes[1].set(ylabel="Standardized governing − sham scenario effect",
                title="Matched-control specificity")
    axes[1].grid(axis="y", alpha=0.18)
    fig.suptitle("Relational information is stronger outside the formal sparse J component")
    save(fig, "final_channel_performance")


def figure_binding_behavior(phase5: dict, phase6: dict) -> None:
    scenarios = sorted(phase5["scenario_values"])
    behavior = np.asarray([phase5["scenario_values"][s]["behavior"] for s in scenarios])
    series = [
        ("Readable J", np.asarray([phase5["scenario_values"][s]["j_workspace"] for s in scenarios]), "readable_j", COLORS["purple"]),
        ("Formal $h_J$", np.asarray([phase6["aggregate"]["h_j_k25"]["scenario_s"][s] for s in scenarios]), "h_j_k25", COLORS["blue"]),
        ("Non-J $h_R$", np.asarray([phase6["aggregate"]["h_r_k25"]["scenario_s"][s] for s in scenarios]), "h_r_k25", COLORS["orange"]),
        ("Raw $h$", np.asarray([phase6["aggregate"]["raw"]["scenario_s"][s] for s in scenarios]), "raw", COLORS["green"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0), constrained_layout=True)
    for ax, (name, x, key, color) in zip(axes.flat, series):
        assoc = phase6["h5_associations"][key]
        ax.scatter(x, behavior, s=18, alpha=0.72, color=color, edgecolor="none")
        ax.axhline(0, color="#777777", linewidth=0.6)
        ax.axvline(0, color="#777777", linewidth=0.6)
        ax.set(title=f"{name}: Spearman ρ={assoc['spearman_rho']:.3f}",
               xlabel="Scenario-level internal binding score", ylabel="Behavior DID")
        ax.grid(alpha=0.15)
    fig.suptitle("Internal signal magnitude does not explain between-scenario behavior magnitude")
    save(fig, "final_binding_behavior")



def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 160, "axes.titleweight": "semibold",
    })
    phase5 = json.loads((ROOT / "artifacts" / "processed" / "confirmatory_h1_h3.json").read_text())
    phase6 = json.loads((ROOT / "artifacts" / "processed" / "confirmatory_h4_h5.json").read_text())
    records, _ = load_records()
    figure_layerwise(records)
    figure_workspace(phase5)
    figure_channels(phase5, phase6)
    figure_binding_behavior(phase5, phase6)


if __name__ == "__main__":
    main()
