"""Phase 6 full-vocabulary formal J decomposition for all pilot residuals."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import modal

try:
    from src.modal_phase3 import (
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
except ModuleNotFoundError:
    from modal_phase3 import (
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


RUN_ID = "formal-full-v1"
DICTIONARY_SIZE = 151643
LAYERS = [12, 15, 18]
CORRELATION_RTOL = 1e-7
NNLS_TOLERANCE = 1e-8

phase6_image = (
    base_image
    .pip_install("scipy==1.18.0")
    .add_local_file(ROOT / "src" / "modal_phase3.py", "/root/modal_phase3.py", copy=True)
)

app = modal.App("jbind100-phase6")


@app.function(
    image=phase6_image,
    gpu="L40S",
    volumes={"/cache": cache_volume, "/results": results_volume},
    cpu=4,
    memory=32768,
    timeout=3600,
    startup_timeout=2700,
)
def decompose_all() -> dict:
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from jlens import JacobianLens, from_hf
    from scipy.optimize import lsq_linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    root = Path("/results") / "phase6" / RUN_ID
    summary_path = root / "summary.json"
    if summary_path.exists():
        cached = json.loads(summary_path.read_text())
        if cached.get("status") == "pass" and cached.get("state_layers") == 7200:
            return {
                "status": "pass",
                "resumed_complete": True,
                "summary_path": str(summary_path),
                "state_layers": 7200,
                "total_s": 0.0,
            }

    input_specs = [
        ("dev", Path("/results/phase4/dev-v2"), 480, 20),
        ("confirm", Path("/results/phase5/confirm-v1"), 1920, 77),
    ]
    source_shards = []
    for split, source_root, expected_records, expected_shards in input_specs:
        source_summary = json.loads((source_root / "summary.json").read_text())
        if source_summary["records"] != expected_records or len(source_summary["shards"]) != expected_shards:
            raise RuntimeError(f"source summary mismatch: {split}")
        for name, digest in sorted(source_summary["shards"].items()):
            path = source_root / "shards" / name
            if _sha256(path) != digest:
                raise RuntimeError(f"source shard checksum mismatch: {split}/{name}")
            source_shards.append((split, name, path, digest))
    if len(source_shards) != 97:
        raise RuntimeError("expected 97 source shards")

    model_path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir="/cache/huggingface"))
    lens_path = Path(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_REVISION, cache_dir="/cache/huggingface"))
    if _sha256(lens_path) != LENS_SHA256:
        raise RuntimeError("lens checksum mismatch")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.eval()
    wrapper = from_hf(model, tokenizer, force_bos=False)
    lens = JacobianLens.load(str(lens_path))
    head = wrapper._lm_head.weight[:DICTIONARY_SIZE].detach()
    gain = wrapper._final_norm.weight.detach()

    def pursue(atoms: torch.Tensor, target_cpu: torch.Tensor) -> dict:
        target = target_cpu.float().to("cuda")
        remainder = target.clone()
        active: list[int] = []
        coefficients = np.empty(0, dtype=np.float32)
        threshold = CORRELATION_RTOL * max(float(target.norm()), 1.0)
        snapshots = {}
        for iteration in range(25):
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
                target_cpu.float().numpy().astype(np.float64),
                bounds=(0.0, np.inf),
                method="bvls",
                tol=NNLS_TOLERANCE,
                max_iter=max(100, 3 * len(active)),
            )
            if not fit.success:
                raise RuntimeError(f"BVLS failure: {fit.message}")
            coefficients = fit.x.astype(np.float32)
            coefficient_gpu = torch.tensor(coefficients, device="cuda")
            remainder = target - coefficient_gpu @ atoms[torch.tensor(active, device="cuda")]
            if iteration + 1 == 10:
                snapshots[10] = (
                    active.copy(), coefficients.copy(), (target - remainder).cpu(), remainder.cpu()
                )
        if 10 not in snapshots:
            snapshots[10] = (
                active.copy(), coefficients.copy(), (target - remainder).cpu(), remainder.cpu()
            )
        snapshots[25] = (
            active.copy(), coefficients.copy(), (target - remainder).cpu(), remainder.cpu()
        )
        result = {}
        target_sq = float(target @ target)
        for k, (ids, coeffs, reconstruction, residual) in snapshots.items():
            residual_sq = float(residual.float() @ residual.float())
            result[k] = {
                "active_ids": ids,
                "coefficients": coeffs.tolist(),
                "h_j": reconstruction.float(),
                "h_r": residual.float(),
                "iterations": len(ids),
                "remainder_norm": float(residual.float().norm()),
                "explained_squared_norm": 0.0 if target_sq == 0 else 1.0 - residual_sq / target_sq,
                "identity_max_abs": float((reconstruction.float() + residual.float() - target_cpu.float()).abs().max()),
            }
        return result

    output_hashes = {}
    state_layers_completed = 0
    skipped_files = 0
    failures = []
    explained_k25 = []
    explained_k10 = []
    max_identity_error = 0.0
    layer_timings = {}
    torch.cuda.reset_peak_memory_stats()

    for layer_position, layer in enumerate(LAYERS):
        layer_started = time.monotonic()
        dictionary_started = time.monotonic()
        projection = head.float() * gain.float()
        dictionary = projection @ lens.jacobians[layer].to("cuda")
        del projection
        norms = dictionary.norm(dim=1)
        atoms = torch.zeros_like(dictionary)
        nonzero = norms > 0
        atoms[nonzero] = dictionary[nonzero] / norms[nonzero, None]
        del dictionary, norms, nonzero
        torch.cuda.synchronize()
        dictionary_build_s = time.monotonic() - dictionary_started

        layer_states = 0
        for split, source_name, source_path, source_digest in source_shards:
            output_name = f"{split}-{source_name.removesuffix('.pt')}-layer-{layer:02d}.pt"
            target_path = root / "shards" / output_name
            sidecar = target_path.with_suffix(".sha256")
            source = torch.load(source_path, map_location="cpu", weights_only=True)
            count = len(source["records"])
            if target_path.exists() and sidecar.exists() and _sha256(target_path) == sidecar.read_text().strip():
                existing = torch.load(target_path, map_location="cpu", weights_only=True)
                if len(existing["records"]) != count or existing["layer"] != layer:
                    raise RuntimeError(f"invalid resumed output: {target_path}")
                output_hashes[output_name] = sidecar.read_text().strip()
                state_layers_completed += count
                layer_states += count
                skipped_files += 1
                explained_k25.extend(existing["diagnostics"]["explained_k25"])
                explained_k10.extend(existing["diagnostics"]["explained_k10"])
                max_identity_error = max(max_identity_error, existing["diagnostics"]["max_identity_error"])
                continue

            raw_states = source["residuals"][:, layer_position].float()
            h_j_25 = []
            h_r_25 = []
            h_j_10 = []
            h_r_10 = []
            sparse = []
            file_explained_25 = []
            file_explained_10 = []
            file_identity = 0.0
            for record, raw in zip(source["records"], raw_states):
                try:
                    decomposition = pursue(atoms, raw)
                except Exception as error:
                    failures.append({
                        "prompt_id": record["prompt_id"], "layer": layer, "error": repr(error)
                    })
                    _atomic_json(root / "failures.json", {"failures": failures})
                    results_volume.commit()
                    raise
                h_j_25.append(decomposition[25]["h_j"])
                h_r_25.append(decomposition[25]["h_r"])
                h_j_10.append(decomposition[10]["h_j"])
                h_r_10.append(decomposition[10]["h_r"])
                file_explained_25.append(decomposition[25]["explained_squared_norm"])
                file_explained_10.append(decomposition[10]["explained_squared_norm"])
                file_identity = max(
                    file_identity,
                    decomposition[25]["identity_max_abs"],
                    decomposition[10]["identity_max_abs"],
                )
                sparse.append({
                    "prompt_id": record["prompt_id"],
                    "k25_active_ids": decomposition[25]["active_ids"],
                    "k25_coefficients": decomposition[25]["coefficients"],
                    "k10_active_ids": decomposition[10]["active_ids"],
                    "k10_coefficients": decomposition[10]["coefficients"],
                    "k25_remainder_norm": decomposition[25]["remainder_norm"],
                    "k10_remainder_norm": decomposition[10]["remainder_norm"],
                })
            payload = {
                "run_id": RUN_ID,
                "dictionary_mode": "full_vocab_151643",
                "dictionary_size": DICTIONARY_SIZE,
                "layer": layer,
                "source_split": split,
                "source_shard": source_name,
                "source_sha256": source_digest,
                "prompt_sha256": PROMPT_SHA256,
                "records": source["records"],
                "raw": raw_states,
                "h_j_k25": torch.stack(h_j_25),
                "h_r_k25": torch.stack(h_r_25),
                "h_j_k10": torch.stack(h_j_10),
                "h_r_k10": torch.stack(h_r_10),
                "sparse": sparse,
                "diagnostics": {
                    "explained_k25": file_explained_25,
                    "explained_k10": file_explained_10,
                    "max_identity_error": file_identity,
                },
            }
            target_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = target_path.with_suffix(".pt.tmp")
            torch.save(payload, temporary)
            temporary.replace(target_path)
            digest = _sha256(target_path)
            sidecar.write_text(digest + "\n")
            output_hashes[output_name] = digest
            explained_k25.extend(file_explained_25)
            explained_k10.extend(file_explained_10)
            max_identity_error = max(max_identity_error, file_identity)
            state_layers_completed += count
            layer_states += count
            _atomic_json(root / "heartbeat.json", {
                "phase": 6,
                "run_id": RUN_ID,
                "status": "running",
                "layer": layer,
                "completed_state_layers": state_layers_completed,
                "total_state_layers": 7200,
                "last_output": output_name,
                "failures": len(failures),
                "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            })
            results_volume.commit()
        torch.cuda.synchronize()
        layer_timings[str(layer)] = {
            "dictionary_build_s": dictionary_build_s,
            "states": layer_states,
            "total_s": time.monotonic() - layer_started,
        }
        del atoms
        torch.cuda.empty_cache()

    if state_layers_completed != 7200 or failures:
        raise RuntimeError(
            f"incomplete decomposition: {state_layers_completed}, failures={len(failures)}"
        )
    total_s = time.monotonic() - started
    summary = {
        "status": "pass",
        "run_id": RUN_ID,
        "dictionary_mode": "full_vocab_151643",
        "dictionary_size": DICTIONARY_SIZE,
        "dictionary_dtype": "float32",
        "layers": LAYERS,
        "records": 2400,
        "state_layers": state_layers_completed,
        "k_primary": 25,
        "k_sensitivity": 10,
        "correlation_rtol": CORRELATION_RTOL,
        "nnls_tolerance": NNLS_TOLERANCE,
        "model_revision": MODEL_REVISION,
        "lens_revision": LENS_REVISION,
        "lens_sha256": LENS_SHA256,
        "prompt_sha256": PROMPT_SHA256,
        "files": output_hashes,
        "skipped_files": skipped_files,
        "failures": failures,
        "max_identity_error": max_identity_error,
        "explained_k25": {
            "mean": float(np.mean(explained_k25)),
            "median": float(np.median(explained_k25)),
            "min": float(np.min(explained_k25)),
            "max": float(np.max(explained_k25)),
        },
        "explained_k10": {
            "mean": float(np.mean(explained_k10)),
            "median": float(np.median(explained_k10)),
            "min": float(np.min(explained_k10)),
            "max": float(np.max(explained_k10)),
        },
        "layer_timings": layer_timings,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "total_s": total_s,
        "seconds_per_state_layer": total_s / state_layers_completed,
    }
    _atomic_json(summary_path, summary)
    _atomic_json(root / "heartbeat.json", {
        "phase": 6,
        "run_id": RUN_ID,
        "status": "complete",
        "completed_state_layers": 7200,
        "total_state_layers": 7200,
        "failures": 0,
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "summary_sha256": _sha256(summary_path),
    })
    results_volume.commit()
    return {
        "status": "pass",
        "resumed_complete": False,
        "summary_path": str(summary_path),
        "state_layers": 7200,
        "peak_gpu_gib": summary["peak_gpu_gib"],
        "max_identity_error": max_identity_error,
        "total_s": total_s,
        "seconds_per_state_layer": summary["seconds_per_state_layer"],
    }


@app.local_entrypoint()
def main() -> None:
    result = decompose_all.remote()
    local = ROOT / "artifacts" / "modal" / "phase6_launch_result.json"
    _atomic_json(local, result)
    print(json.dumps(result, indent=2, sort_keys=True))
