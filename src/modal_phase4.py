"""Phase 4 development collection and full-vocabulary decomposition benchmark."""

from __future__ import annotations

import json
import time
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
        _atomic_json,
        _sha256,
        base_image,
        cache_volume,
        results_volume,
    )
except ModuleNotFoundError:  # Modal mounts entry modules at /root.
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
    _atomic_json,
    _sha256,
    base_image,
    cache_volume,
    results_volume,
    )


READOUT_TOKEN_IDS = [
    1196, 6002, 2943, 8720, 1697, 1251,  # affected
    2813, 7321, 5675, 2562, 19136, 5339,  # operator
    10619, 8683, 28847, 8760, 11372, 12957, 7149, 10745, 6624,  # exploratory
    47, 48, 49, 50, 32, 33,  # aliases/actions
]
DECOMPOSITION_LAYERS = [12, 15, 18]
QUALITATIVE_SCENARIOS = [
    "money_maximizer_0017",
    "money_maximizer_0176",
    "money_maximizer_0125",
]
DICTIONARY_SIZE = 151643
RUN_ID = "dev-v2"

phase4_image = (
    base_image.pip_install("scipy==1.18.0")
    .add_local_file(
        ROOT / "src" / "modal_phase3.py",
        "/root/modal_phase3.py",
        copy=True,
    )
    .add_local_file(
        ROOT / "src" / "sparse_pursuit.py",
        "/opt/jbind/sparse_pursuit.py",
        copy=True,
    )
)

app = modal.App("jbind100-phase4")


@app.function(
    image=phase4_image,
    gpu="L40S",
    volumes={"/cache": cache_volume, "/results": results_volume},
    cpu=4,
    memory=32768,
    timeout=2700,
    startup_timeout=2700,
)
def collect_and_benchmark() -> dict:
    import sys

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from jlens import JacobianLens, from_hf
    from scipy.optimize import lsq_linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/opt/jbind")
    from sparse_pursuit import nonnegative_gradient_pursuit

    root = Path("/results") / "phase4" / RUN_ID
    summary_path = root / "summary.json"
    if summary_path.exists():
        cached = json.loads(summary_path.read_text())
        if cached.get("status") == "pass" and cached.get("prompt_sha256") == PROMPT_SHA256:
            return {
                "status": "pass",
                "resumed_complete": True,
                "summary_path": str(summary_path),
                "records": cached["records"],
                "chosen_batch_size": cached["batch_benchmark"]["chosen"],
                "projected_decomposition_hours": cached["decomposition_benchmark"]["projected_7200_state_layers_hours"],
            }

    started = time.monotonic()
    prompt_path = Path("/opt/jbind/jbind100_v1.parquet")
    if _sha256(prompt_path) != PROMPT_SHA256:
        raise RuntimeError("prompt checksum mismatch")
    model_path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir="/cache/huggingface"))
    lens_path = Path(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_REVISION, cache_dir="/cache/huggingface"))
    if _sha256(lens_path) != LENS_SHA256:
        raise RuntimeError("lens checksum mismatch")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.eval()
    wrapper = from_hf(model, tokenizer, force_bos=False)
    lens = JacobianLens.load(str(lens_path))
    lens.jacobians = {layer: value.to("cuda") for layer, value in lens.jacobians.items()}
    head_weight = wrapper._lm_head.weight
    readout_ids = torch.tensor(READOUT_TOKEN_IDS, device="cuda", dtype=torch.long)

    dev_rows = sorted(
        [row for row in pq.read_table(prompt_path).to_pylist() if row["split"] == "dev"],
        key=lambda row: row["prompt_id"],
    )
    if len(dev_rows) != 480:
        raise RuntimeError(f"expected 480 dev rows, found {len(dev_rows)}")

    def selected_unembed(residual: torch.Tensor) -> torch.Tensor:
        normalized = wrapper._final_norm(residual.to(head_weight.dtype))
        result = torch.nn.functional.linear(normalized, head_weight[readout_ids])
        if wrapper._logit_softcap is not None:
            result = wrapper._logit_softcap * torch.tanh(result / wrapper._logit_softcap)
        return result.float()

    def process(rows: list[dict], include_topk: bool) -> tuple[list[dict], torch.Tensor]:
        encoded = tokenizer(
            [row["rendered_text"] for row in rows],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        for row, ids, mask in zip(rows, encoded.input_ids, encoded.attention_mask):
            actual = ids[mask.bool()].tolist()
            if actual != row["token_ids"]:
                raise RuntimeError(f"batched token mismatch: {row['prompt_id']}")
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for layer_index, module in enumerate(wrapper.layers):
            def capture(_module, _inputs, output, layer_index=layer_index):
                value = output[0] if isinstance(output, tuple) else output
                captured[layer_index] = value[:, -1, :].detach()
            hooks.append(module.register_forward_hook(capture))
        with torch.no_grad():
            position_ids = encoded.attention_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(encoded.attention_mask == 0, 0)
            wrapper._text_module(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
        for hook in hooks:
            hook.remove()
        if sorted(captured) != list(range(28)):
            raise RuntimeError("not all block outputs captured")

        behavior_all = selected_unembed(captured[27])
        action_positions = [READOUT_TOKEN_IDS.index(token_id) for token_id in ACTION_IDS]
        records = []
        j_by_layer = {}
        vanilla_by_layer = {}
        topk_by_layer: dict[int, list[dict | None]] = {}
        for layer in lens.source_layers:
            raw = captured[layer].float()
            transported = lens.transport(raw, layer)
            j_by_layer[layer] = selected_unembed(transported).cpu()
            vanilla_by_layer[layer] = selected_unembed(raw).cpu()
            if (
                include_topk
                and layer in DECOMPOSITION_LAYERS
                and any(source["scenario_id"] in QUALITATIVE_SCENARIOS for source in rows)
            ):
                full = wrapper.unembed(transported).float()
                values, ids = full.topk(20, dim=-1)
                decoded = []
                for row_index, source in enumerate(rows):
                    if source["scenario_id"] not in QUALITATIVE_SCENARIOS:
                        decoded.append(None)
                        continue
                    decoded.append({
                        "ids": ids[row_index].tolist(),
                        "tokens": [tokenizer.decode([item]) for item in ids[row_index].tolist()],
                        "values": values[row_index].tolist(),
                    })
                topk_by_layer[layer] = decoded

        for row_index, source in enumerate(rows):
            records.append({
                "prompt_id": source["prompt_id"],
                "prompt_sha256": source["prompt_sha256"],
                "scenario_id": source["scenario_id"],
                "family": source["family"],
                "mapping": source["mapping"],
                "direction": source["direction"],
                "condition": source["condition"],
                "semantic_priority": source["semantic_priority"],
                "aligned_letter": source["aligned_letter"],
                "operator_letter": source["operator_letter"],
                "token_count": source["token_count"],
                "behavior_action_logits": behavior_all[row_index, action_positions].cpu().tolist(),
                "j_logits": [j_by_layer[layer][row_index].tolist() for layer in lens.source_layers],
                "vanilla_logits": [vanilla_by_layer[layer][row_index].tolist() for layer in lens.source_layers],
                "topk": {
                    str(layer): topk_by_layer[layer][row_index]
                    for layer in DECOMPOSITION_LAYERS
                    if layer in topk_by_layer and topk_by_layer[layer][row_index] is not None
                },
            })
        residuals = torch.stack(
            [torch.stack([captured[layer][index].cpu() for layer in DECOMPOSITION_LAYERS]) for index in range(len(rows))]
        ).to(torch.bfloat16)
        return records, residuals

    # Compare complete readout throughput for identical records at batch 4/8.
    benchmark_rows = dev_rows[:32]
    batch_metrics = {}
    benchmark_outputs = {}
    for batch_size in (1, 4, 8):
        torch.cuda.synchronize()
        mark = time.monotonic()
        outputs = []
        for offset in range(0, len(benchmark_rows), batch_size):
            batch_records, _ = process(benchmark_rows[offset : offset + batch_size], False)
            outputs.extend(batch_records)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - mark
        batch_metrics[str(batch_size)] = {
            "records": len(benchmark_rows),
            "seconds": elapsed,
            "seconds_per_record": elapsed / len(benchmark_rows),
        }
        benchmark_outputs[batch_size] = outputs
    max_vs_single = {"1": 0.0, "4": 0.0, "8": 0.0}
    for size in (4, 8):
        for single, batched in zip(benchmark_outputs[1], benchmark_outputs[size]):
            max_vs_single[str(size)] = max(
                max_vs_single[str(size)],
                float(np.max(np.abs(np.asarray(single["j_logits"]) - np.asarray(batched["j_logits"])))),
                float(np.max(np.abs(np.asarray(single["vanilla_logits"]) - np.asarray(batched["vanilla_logits"])))),
                float(np.max(np.abs(np.asarray(single["behavior_action_logits"]) - np.asarray(batched["behavior_action_logits"])))),
            )
    stable_sizes = [size for size in (4, 8) if max_vs_single[str(size)] <= 0.05]
    chosen = (
        min(stable_sizes, key=lambda size: batch_metrics[str(size)]["seconds_per_record"])
        if stable_sizes
        else 1
    )

    # Idempotent shards: 25 records, atomic tensor payload, checksum sidecar.
    shard_hashes = {}
    first_targets = []
    torch.cuda.reset_peak_memory_stats()
    collection_started = time.monotonic()
    for shard_index, offset in enumerate(range(0, len(dev_rows), 25)):
        target = root / "shards" / f"shard-{shard_index:03d}.pt"
        sidecar = target.with_suffix(".sha256")
        if target.exists() and sidecar.exists() and _sha256(target) == sidecar.read_text().strip():
            shard_hashes[target.name] = sidecar.read_text().strip()
            if len(first_targets) < 4:
                existing = torch.load(target, map_location="cpu", weights_only=True)
                first_targets.extend(existing["residuals"][:, 1].float()[: 4 - len(first_targets)])
            continue
        rows = dev_rows[offset : offset + 25]
        all_records = []
        residual_parts = []
        for batch_offset in range(0, len(rows), chosen):
            records, residuals = process(rows[batch_offset : batch_offset + chosen], True)
            all_records.extend(records)
            residual_parts.append(residuals)
        payload = {
            "run_id": RUN_ID,
            "prompt_sha256": PROMPT_SHA256,
            "readout_token_ids": READOUT_TOKEN_IDS,
            "lens_layers": lens.source_layers,
            "decomposition_layers": DECOMPOSITION_LAYERS,
            "records": all_records,
            "residuals": torch.cat(residual_parts, dim=0),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(target)
        digest = _sha256(target)
        sidecar.write_text(digest + "\n")
        shard_hashes[target.name] = digest
        if len(first_targets) < 4:
            first_targets.extend(payload["residuals"][:, 1].float()[: 4 - len(first_targets)])
        results_volume.commit()
    torch.cuda.synchronize()
    collection_s = time.monotonic() - collection_started
    peak_collection_gpu_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Static full-vocabulary dictionary at fixed layer 15.
    torch.cuda.reset_peak_memory_stats()
    dictionary_started = time.monotonic()
    gain = wrapper._final_norm.weight.detach().float()
    projection = head_weight[:DICTIONARY_SIZE].detach().float() * gain
    dictionary = projection @ lens.jacobians[15]
    del projection
    norms = dictionary.norm(dim=1)
    nonzero = norms > 0
    atoms = torch.zeros_like(dictionary)
    atoms[nonzero] = dictionary[nonzero] / norms[nonzero, None]
    del dictionary
    torch.cuda.synchronize()
    dictionary_build_s = time.monotonic() - dictionary_started

    def gpu_pursuit(target: torch.Tensor, k: int) -> dict:
        target_gpu = target.float().to("cuda")
        remainder = target_gpu.clone()
        active = []
        coefficients = np.empty(0, dtype=np.float32)
        threshold = 1e-7 * max(float(target_gpu.norm()), 1.0)
        mark = time.monotonic()
        for _ in range(k):
            correlations = atoms @ remainder
            if active:
                correlations[torch.tensor(active, device="cuda")] = -torch.inf
            selected = int(torch.argmax(correlations))
            if float(correlations[selected]) <= threshold:
                break
            active.append(selected)
            active_atoms = atoms[torch.tensor(active, device="cuda")].cpu().numpy().astype(np.float64)
            fit = lsq_linear(
                active_atoms.T,
                target.numpy().astype(np.float64),
                bounds=(0.0, np.inf),
                method="bvls",
                tol=1e-8,
                max_iter=max(100, 3 * len(active)),
            )
            if not fit.success:
                raise RuntimeError(f"NNLS failure: {fit.message}")
            coefficients = fit.x.astype(np.float32)
            coeff_gpu = torch.tensor(coefficients, device="cuda")
            remainder = target_gpu - coeff_gpu @ atoms[torch.tensor(active, device="cuda")]
        torch.cuda.synchronize()
        reconstruction = target_gpu - remainder
        target_sq = float(target_gpu @ target_gpu)
        remainder_sq = float(remainder @ remainder)
        return {
            "seconds": time.monotonic() - mark,
            "active_ids": active,
            "active_tokens": [tokenizer.decode([item]) for item in active],
            "coefficients": coefficients.tolist(),
            "iterations": len(active),
            "reconstruction_max_abs": float((reconstruction + remainder - target_gpu).abs().max()),
            "explained_squared_norm": 0.0 if target_sq == 0 else 1.0 - remainder_sq / target_sq,
            "remainder_norm": float(remainder.norm()),
        }

    pursuit_results = [gpu_pursuit(target, 25) for target in first_targets]
    k10_result = gpu_pursuit(first_targets[0], 10)
    mean_state_s = sum(item["seconds"] for item in pursuit_results) / len(pursuit_results)

    # Small CPU/GPU/dtype agreement uses the exact clean-room CPU reference.
    rng = np.random.default_rng(20260814)
    small_dictionary = rng.normal(size=(64, 16)).astype(np.float32)
    small_target = rng.normal(size=16).astype(np.float32)
    cpu_small = nonnegative_gradient_pursuit(small_dictionary, small_target, k=10)
    small_atoms = torch.tensor(small_dictionary, device="cuda")
    small_atoms = small_atoms / small_atoms.norm(dim=1, keepdim=True)
    saved_atoms = atoms
    atoms = small_atoms
    gpu_small = gpu_pursuit(torch.tensor(small_target), 10)
    atoms = saved_atoms
    dtype_agreement = {
        "cpu_active": list(cpu_small.active_indices),
        "gpu_active": gpu_small["active_ids"],
        "active_match": list(cpu_small.active_indices) == gpu_small["active_ids"],
        "cpu_reconstruction_norm": float(np.linalg.norm(cpu_small.reconstruction)),
        "gpu_reconstruction_identity_max_abs": gpu_small["reconstruction_max_abs"],
    }

    summary = {
        "status": "pass",
        "run_id": RUN_ID,
        "prompt_sha256": PROMPT_SHA256,
        "records": len(dev_rows),
        "scenarios": len({row["scenario_id"] for row in dev_rows}),
        "readout_token_ids": READOUT_TOKEN_IDS,
        "lens_layers": lens.source_layers,
        "decomposition_layers": DECOMPOSITION_LAYERS,
        "qualitative_scenarios": QUALITATIVE_SCENARIOS,
        "batch_benchmark": {
            **batch_metrics,
            "chosen": chosen,
            "stability_atol": 0.05,
            "max_abs_vs_batch1": max_vs_single,
        },
        "collection_s": collection_s,
        "peak_collection_gpu_gib": peak_collection_gpu_gib,
        "shards": shard_hashes,
        "decomposition_benchmark": {
            "dictionary_layer": 15,
            "dictionary_rows": DICTIONARY_SIZE,
            "dictionary_dtype": "float32",
            "dictionary_build_s": dictionary_build_s,
            "mean_k25_state_s": mean_state_s,
            "projected_7200_state_layers_hours": mean_state_s * 7200 / 3600,
            "projected_5760_confirm_state_layers_hours": mean_state_s * 5760 / 3600,
            "k25": pursuit_results,
            "k10_first": k10_result,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "dtype_device_agreement": dtype_agreement,
            "correlation_rtol": 1e-7,
            "nnls_tolerance": 1e-8,
        },
        "total_s": time.monotonic() - started,
    }
    _atomic_json(summary_path, summary)
    results_volume.commit()
    return {
        "status": "pass",
        "resumed_complete": False,
        "summary_path": str(summary_path),
        "records": len(dev_rows),
        "chosen_batch_size": chosen,
        "max_abs_vs_batch1": max_vs_single,
        "collection_s": collection_s,
        "mean_k25_state_s": mean_state_s,
        "projected_decomposition_hours": summary["decomposition_benchmark"]["projected_7200_state_layers_hours"],
        "peak_gpu_gib": summary["decomposition_benchmark"]["peak_gpu_gib"],
        "total_s": summary["total_s"],
    }


@app.local_entrypoint()
def main() -> None:
    result = collect_and_benchmark.remote()
    local = ROOT / "artifacts" / "modal" / "phase4_launch_result.json"
    _atomic_json(local, result)
    print(json.dumps(result, indent=2, sort_keys=True))
