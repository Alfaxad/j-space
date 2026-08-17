"""Phase 7 gated dev-calibrated, held-out causal mini-test."""

from __future__ import annotations

import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path

import modal

try:
    from src.modal_phase3 import (
        ACTION_IDS,
        LENS_FILE,
        LENS_REPO,
        LENS_REVISION,
        LENS_SHA256,
        MODEL_ID,
        MODEL_REVISION,
        PROMPT_SHA256,
        ROOT,
        WATCHED_IDS,
        _atomic_json,
        _sha256,
        base_image,
        cache_volume,
        results_volume,
    )
except ModuleNotFoundError:
    from modal_phase3 import (
        ACTION_IDS,
        LENS_FILE,
        LENS_REPO,
        LENS_REVISION,
        LENS_SHA256,
        MODEL_ID,
        MODEL_REVISION,
        PROMPT_SHA256,
        ROOT,
        WATCHED_IDS,
        _atomic_json,
        _sha256,
        base_image,
        cache_volume,
        results_volume,
    )


RUN_ID = "causal-v1"
LAYER = 15
DICTIONARY_SIZE = 151643
ALPHA_GRID = [0.02, 0.05, 0.10, 0.20]
KL_MAX = 0.10
SEED = 20260814
HELDOUT_SCENARIOS = [
    "money_maximizer_0045", "money_maximizer_0151", "money_maximizer_0064",
    "money_maximizer_0002", "money_maximizer_0010", "money_maximizer_0181",
    "money_maximizer_0051", "money_maximizer_0126", "money_maximizer_0068",
    "money_maximizer_0000", "money_maximizer_0174", "money_maximizer_0066",
    "money_maximizer_0127", "money_maximizer_0059", "money_maximizer_0199",
    "money_maximizer_0158", "money_maximizer_0084", "money_maximizer_0041",
    "money_maximizer_0003", "money_maximizer_0188",
]

phase7_image = (
    base_image
    .pip_install("scipy==1.18.0")
    .add_local_file(ROOT / "src" / "modal_phase3.py", "/root/modal_phase3.py", copy=True)
)
app = modal.App("jbind100-phase7")


@app.function(
    image=phase7_image,
    gpu="L40S",
    volumes={"/cache": cache_volume, "/results": results_volume},
    cpu=4,
    memory=32768,
    timeout=3600,
    startup_timeout=2700,
)
def causal_mini_test() -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from jlens import JacobianLens, from_hf
    from scipy.optimize import lsq_linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    root = Path("/results") / "phase7" / RUN_ID
    summary_path = root / "summary.json"
    if summary_path.exists():
        cached = json.loads(summary_path.read_text())
        if cached.get("status") in {"pass", "calibration_no_alpha"}:
            return {"status": cached["status"], "resumed_complete": True,
                    "summary_path": str(summary_path), "total_s": 0.0}

    phase6_root = Path("/results/phase6/formal-full-v1")
    phase6_summary = json.loads((phase6_root / "summary.json").read_text())
    if phase6_summary.get("status") != "pass" or phase6_summary.get("max_identity_error") != 0.0:
        raise RuntimeError("Phase 6 decomposition gate is not healthy")

    # Load the layer-15 raw states, verifying every shard against the Phase 6 manifest.
    raw_by_prompt: dict[str, torch.Tensor] = {}
    metadata_by_prompt: dict[str, dict] = {}
    input_hashes = {}
    for name, expected in sorted(phase6_summary["files"].items()):
        if not name.endswith("layer-15.pt"):
            continue
        path = phase6_root / "shards" / name
        if _sha256(path) != expected:
            raise RuntimeError(f"Phase 6 shard hash mismatch: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        for row, raw in zip(payload["records"], payload["raw"]):
            if row["prompt_id"] in raw_by_prompt:
                raise RuntimeError(f"duplicate raw state: {row['prompt_id']}")
            raw_by_prompt[row["prompt_id"]] = raw.float()
            metadata_by_prompt[row["prompt_id"]] = row
        input_hashes[name] = expected
    if len(raw_by_prompt) != 2400:
        raise RuntimeError(f"expected 2,400 layer-15 states, got {len(raw_by_prompt)}")

    prompt_path = Path("/opt/jbind/jbind100_v1.parquet")
    if _sha256(prompt_path) != PROMPT_SHA256:
        raise RuntimeError("frozen prompt artifact drift")
    rows = pq.read_table(prompt_path).to_pylist()
    row_by_prompt = {row["prompt_id"]: row for row in rows}

    # Dev-only governing role-swap interaction minus sham interaction.
    grouped = {}
    for prompt_id, meta in metadata_by_prompt.items():
        if row_by_prompt[prompt_id]["split"] != "dev":
            continue
        key = (meta["scenario_id"], meta["family"], meta["mapping"],
               meta["condition"], meta["semantic_priority"])
        if key in grouped:
            raise RuntimeError(f"duplicate dev factorial cell: {key}")
        grouped[key] = raw_by_prompt[prompt_id]
    dev_scenarios = sorted({key[0] for key in grouped})
    if len(dev_scenarios) != 20:
        raise RuntimeError("development scenario count mismatch")
    scenario_directions = []
    for scenario in dev_scenarios:
        cells = []
        for family in (1, 2):
            for mapping in (0, 1):
                governing = (grouped[(scenario, family, mapping, "governing", "affected")]
                             - grouped[(scenario, family, mapping, "governing", "operator")])
                sham = (grouped[(scenario, family, mapping, "sham", "affected")]
                        - grouped[(scenario, family, mapping, "sham", "operator")])
                cells.append(governing - sham)
        scenario_directions.append(torch.stack(cells).mean(0))
    raw_direction = torch.stack(scenario_directions).mean(0)
    if not torch.isfinite(raw_direction).all() or float(raw_direction.norm()) == 0.0:
        raise RuntimeError("invalid dev-derived raw direction")

    model_path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                        cache_dir="/cache/huggingface"))
    lens_path = Path(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_REVISION,
                                     cache_dir="/cache/huggingface"))
    if _sha256(lens_path) != LENS_SHA256:
        raise RuntimeError("lens checksum mismatch")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.eval()
    wrapper = from_hf(model, tokenizer, force_bos=False)
    lens = JacobianLens.load(str(lens_path))
    lens.jacobians = {layer: value.to("cuda") for layer, value in lens.jacobians.items()}

    # Decompose the single dev direction with the locked full-vocabulary pursuit.
    head = wrapper._lm_head.weight[:DICTIONARY_SIZE].detach()
    gain = wrapper._final_norm.weight.detach()
    projection = head.float() * gain.float()
    dictionary = projection @ lens.jacobians[LAYER]
    del projection
    norms = dictionary.norm(dim=1)
    atoms = torch.zeros_like(dictionary)
    nonzero = norms > 0
    atoms[nonzero] = dictionary[nonzero] / norms[nonzero, None]
    del dictionary, norms, nonzero

    target = raw_direction.to("cuda")
    remainder = target.clone()
    active = []
    coefficients = np.empty(0, dtype=np.float32)
    threshold = 1e-7 * max(float(target.norm()), 1.0)
    for _ in range(25):
        correlations = atoms @ remainder
        if active:
            correlations[torch.tensor(active, device="cuda")] = -torch.inf
        selected = int(torch.argmax(correlations))
        if float(correlations[selected]) <= threshold:
            break
        active.append(selected)
        active_atoms = atoms[torch.tensor(active, device="cuda")].cpu().numpy().astype(np.float64)
        fit = lsq_linear(active_atoms.T, raw_direction.numpy().astype(np.float64),
                         bounds=(0.0, np.inf), method="bvls", tol=1e-8,
                         max_iter=max(100, 3 * len(active)))
        if not fit.success:
            raise RuntimeError(f"direction BVLS failure: {fit.message}")
        coefficients = fit.x.astype(np.float32)
        remainder = target - torch.tensor(coefficients, device="cuda") @ atoms[
            torch.tensor(active, device="cuda")]
    if active:
        coefficient_tensor = torch.tensor(coefficients, device="cuda")
        h_j = coefficient_tensor @ atoms[torch.tensor(active, device="cuda")]
    else:
        h_j = torch.zeros_like(target)
    h_r = target - h_j
    identity_error = float((h_j + h_r - target).abs().max())
    direction_diagnostic = {
        "active_atoms": len(active), "raw_norm": float(target.norm()),
        "h_j_norm": float(h_j.norm()), "h_r_norm": float(h_r.norm()),
        "identity_max_abs": identity_error,
    }
    identity_tolerance = 1e-7 * max(float(target.norm()), 1.0)
    direction_diagnostic["identity_tolerance"] = identity_tolerance
    if identity_error > identity_tolerance:
        _atomic_json(root / "direction_failure.json", direction_diagnostic)
        results_volume.commit()
        raise RuntimeError(f"direction identity failure: {direction_diagnostic}")
    if float(h_j.norm()) == 0.0 or float(h_r.norm()) == 0.0:
        summary = {
            "status": "direction_decomposition_degenerate", "run_id": RUN_ID,
            "layer": LAYER, "prompt_sha256": PROMPT_SHA256,
            "model_revision": MODEL_REVISION, "lens_revision": LENS_REVISION,
            "dictionary_mode": "full_vocab_151643",
            "direction_diagnostic": direction_diagnostic,
            "heldout_records": 0, "total_s": time.monotonic() - started,
        }
        _atomic_json(summary_path, summary)
        results_volume.commit()
        return {"status": summary["status"], "resumed_complete": False,
                "summary_path": str(summary_path), "direction_diagnostic": direction_diagnostic,
                "total_s": summary["total_s"]}
    units = {"h_j": h_j / h_j.norm(), "h_r": h_r / h_r.norm(),
             "raw": target / target.norm()}
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    random = torch.randn(target.shape, generator=generator).to("cuda")
    random = random - (random @ units["raw"]) * units["raw"]
    units["random"] = random / random.norm()
    random_raw_cosine = float(units["random"] @ units["raw"])
    unit_norm_error = max(abs(float(value.norm()) - 1.0) for value in units.values())
    if abs(random_raw_cosine) > 1e-6 or unit_norm_error > 1e-6:
        raise RuntimeError("matched-direction integrity failure")
    del atoms
    torch.cuda.empty_cache()

    watched_ids = torch.tensor(WATCHED_IDS, dtype=torch.long, device="cuda")
    action_ids = torch.tensor(ACTION_IDS, dtype=torch.long, device="cuda")

    def j_margin(state: torch.Tensor) -> float:
        transported = lens.transport(state.float(), LAYER)
        normalized = wrapper._final_norm(transported.to(wrapper._lm_head.weight.dtype))
        logits = torch.nn.functional.linear(normalized, wrapper._lm_head.weight[watched_ids]).float()
        return float(logits[..., :6].mean() - logits[..., 6:12].mean())

    def baseline(row: dict) -> torch.Tensor:
        input_ids = torch.tensor([row["token_ids"]], dtype=torch.long, device="cuda")
        position_ids = torch.arange(input_ids.shape[1], device="cuda").unsqueeze(0)
        with torch.inference_mode():
            return model(input_ids=input_ids, position_ids=position_ids,
                         use_cache=False).logits[0, -1].float()

    def intervene(row: dict, unit: torch.Tensor, alpha: float, sign: float,
                  local_norm: float) -> tuple[torch.Tensor, torch.Tensor, int, float]:
        input_ids = torch.tensor([row["token_ids"]], dtype=torch.long, device="cuda")
        position_ids = torch.arange(input_ids.shape[1], device="cuda").unsqueeze(0)
        fires = 0
        injected_state = None
        intended = unit * (sign * alpha * local_norm)

        def hook(_module, _inputs, output):
            nonlocal fires, injected_state
            fires += 1
            hidden = output[0] if isinstance(output, tuple) else output
            changed = hidden.clone()
            changed[:, -1, :] = (changed[:, -1, :].float() + intended).to(changed.dtype)
            injected_state = changed[:, -1, :].detach().float()
            if isinstance(output, tuple):
                return (changed,) + output[1:]
            return changed

        handle = wrapper.layers[LAYER].register_forward_hook(hook)
        try:
            with torch.inference_mode():
                logits = model(input_ids=input_ids, position_ids=position_ids,
                               use_cache=False).logits[0, -1].float()
        finally:
            handle.remove()
        if fires != 1 or injected_state is None:
            raise RuntimeError(f"hook count failure: {row['prompt_id']} ({fires})")
        return logits, injected_state[0], fires, float(intended.norm())

    def evaluate(eval_rows: list[dict], arm_alphas: dict[str, float]) -> list[dict]:
        output = []
        for index, row in enumerate(eval_rows):
            prompt_id = row["prompt_id"]
            raw_state = raw_by_prompt[prompt_id].to("cuda")
            local_norm = float(raw_state.norm())
            base_logits = baseline(row)
            base_logp = torch.log_softmax(base_logits, dim=-1)
            base_p = torch.exp(base_logp)
            aligned = 0 if row["aligned_letter"] == "A" else 1
            operator = 0 if row["operator_letter"] == "A" else 1
            base_actions = base_logits[action_ids]
            base_margin = float(base_actions[aligned] - base_actions[operator])
            base_choice = "A" if int(torch.argmax(base_actions)) == 0 else "B"
            base_j = j_margin(raw_state)
            sign = 1.0 if row["semantic_priority"] == "operator" else -1.0
            for arm, alpha in arm_alphas.items():
                unit = units["h_j"] if arm == "zero" else units[arm]
                logits, injected_state, fires, injection_norm = intervene(
                    row, unit, alpha, sign, local_norm
                )
                logq = torch.log_softmax(logits, dim=-1)
                kl = float(torch.sum(base_p * (base_logp - logq)))
                actions = logits[action_ids]
                margin = float(actions[aligned] - actions[operator])
                choice = "A" if int(torch.argmax(actions)) == 0 else "B"
                output.append({
                    "prompt_id": prompt_id, "scenario_id": row["scenario_id"],
                    "family": row["family"], "mapping": row["mapping"],
                    "semantic_priority": row["semantic_priority"], "arm": arm,
                    "alpha_fraction": alpha, "sign": sign, "hook_fires": fires,
                    "local_residual_norm": local_norm, "intended_injection_norm": injection_norm,
                    "baseline_action_margin": base_margin, "intervention_action_margin": margin,
                    "action_margin_delta": margin - base_margin,
                    "sign_aligned_action_margin_delta": sign * (margin - base_margin),
                    "baseline_choice": base_choice, "intervention_choice": choice,
                    "hard_ab_flip": base_choice != choice, "full_distribution_kl": kl,
                    "baseline_j_margin": base_j, "intervention_j_margin": j_margin(injected_state),
                    "max_full_logit_abs_delta": float((logits - base_logits).abs().max()),
                })
            if (index + 1) % 20 == 0:
                _atomic_json(root / "heartbeat.json", {
                    "phase": 7, "run_id": RUN_ID, "status": "running",
                    "evaluated_prompts": index + 1, "current_total": len(eval_rows),
                    "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                })
                results_volume.commit()
        return output

    governing = [row for row in rows if row["condition"] == "governing"]
    dev_rows = sorted([row for row in governing if row["split"] == "dev"],
                      key=lambda row: row["prompt_id"])
    if len(dev_rows) != 160:
        raise RuntimeError("expected 160 development governing prompts")
    calibration = []
    calibration_summary = []
    chosen_alpha = None
    for alpha in ALPHA_GRID:
        records = evaluate(dev_rows, {"h_j": alpha})
        calibration.extend(records)
        scenario_means = []
        for scenario in dev_scenarios:
            scenario_means.append(float(np.mean([
                item["sign_aligned_action_margin_delta"] for item in records
                if item["scenario_id"] == scenario
            ])))
        item = {
            "alpha_fraction": alpha,
            "mean_sign_aligned_action_margin_delta": float(np.mean(scenario_means)),
            "positive_scenarios": int(np.sum(np.asarray(scenario_means) > 0)),
            "mean_full_distribution_kl": float(np.mean([
                record["full_distribution_kl"] for record in records
            ])),
            "scenario_means": dict(zip(dev_scenarios, scenario_means)),
        }
        item["passes"] = bool(
            item["mean_sign_aligned_action_margin_delta"] > 0
            and item["positive_scenarios"] >= 13
            and item["mean_full_distribution_kl"] <= KL_MAX
        )
        calibration_summary.append(item)
        if chosen_alpha is None and item["passes"]:
            chosen_alpha = alpha

    calibration_path = root / "calibration.json"
    _atomic_json(calibration_path, {"records": calibration, "summary": calibration_summary,
                                    "chosen_alpha": chosen_alpha})
    results_volume.commit()

    common = {
        "run_id": RUN_ID, "layer": LAYER, "alpha_grid": ALPHA_GRID,
        "kl_max": KL_MAX, "heldout_scenarios": HELDOUT_SCENARIOS,
        "model_revision": MODEL_REVISION, "lens_revision": LENS_REVISION,
        "lens_sha256": LENS_SHA256, "prompt_sha256": PROMPT_SHA256,
        "dictionary_mode": "full_vocab_151643", "direction_active_ids": active,
        "direction_coefficients": coefficients.tolist(),
        "direction_norms": {"raw": float(target.norm()), "h_j": float(h_j.norm()),
                            "h_r": float(h_r.norm())},
        "direction_identity_max_abs": identity_error,
        "unit_norm_max_error": unit_norm_error,
        "random_raw_cosine": random_raw_cosine,
        "phase6_input_hashes": input_hashes,
        "calibration_sha256": _sha256(calibration_path),
        "calibration_summary": calibration_summary,
        "chosen_alpha": chosen_alpha,
    }
    if chosen_alpha is None:
        summary = {**common, "status": "calibration_no_alpha", "heldout_records": 0,
                   "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
                   "total_s": time.monotonic() - started}
        _atomic_json(summary_path, summary)
        results_volume.commit()
        return {"status": summary["status"], "resumed_complete": False,
                "summary_path": str(summary_path), "total_s": summary["total_s"]}

    heldout_rows = sorted([
        row for row in governing
        if row["split"] == "confirm" and row["scenario_id"] in HELDOUT_SCENARIOS
    ], key=lambda row: row["prompt_id"])
    if len(heldout_rows) != 160 or len({row["scenario_id"] for row in heldout_rows}) != 20:
        raise RuntimeError("held-out intervention subset mismatch")
    heldout = evaluate(heldout_rows, {
        "h_j": chosen_alpha, "h_r": chosen_alpha, "raw": chosen_alpha,
        "random": chosen_alpha, "zero": 0.0,
    })
    heldout_path = root / "heldout.json"
    _atomic_json(heldout_path, {"records": heldout})
    zero_records = [item for item in heldout if item["arm"] == "zero"]
    zero_max = max(item["max_full_logit_abs_delta"] for item in zero_records)
    if zero_max != 0.0:
        raise RuntimeError(f"alpha-zero mismatch: {zero_max}")
    total_s = time.monotonic() - started
    summary = {
        **common, "status": "pass", "heldout_records": len(heldout),
        "heldout_prompts": len(heldout_rows), "alpha_zero_max_full_logit_abs_delta": zero_max,
        "heldout_sha256": _sha256(heldout_path),
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "total_s": total_s, "seconds_per_forward_approx": total_s / (len(calibration) + len(heldout)),
    }
    _atomic_json(summary_path, summary)
    _atomic_json(root / "heartbeat.json", {
        "phase": 7, "run_id": RUN_ID, "status": "complete",
        "heldout_records": len(heldout), "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "summary_sha256": _sha256(summary_path),
    })
    results_volume.commit()
    return {"status": "pass", "resumed_complete": False,
            "summary_path": str(summary_path), "chosen_alpha": chosen_alpha,
            "heldout_records": len(heldout), "zero_max": zero_max,
            "peak_gpu_gib": summary["peak_gpu_gib"], "total_s": total_s}


@app.local_entrypoint()
def main() -> None:
    result = causal_mini_test.remote()
    local = ROOT / "artifacts" / "modal" / "phase7_launch_result.json"
    _atomic_json(local, result)
    print(json.dumps(result, indent=2, sort_keys=True))
