"""Modal Phase 3 compatibility, comprehension, and resumability gate.

This file deliberately performs no confirmatory-set inference.  It uploads the
already-frozen development prompt artifact to a private Modal image, uses the
exact pinned public model/lens revisions, and writes restart-safe evidence to a
persistent result volume.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_REVISION = "a4114d7752d11eb546e6cf372213d7e75526d3a1"
LENS_FILE = (
    "qwen2.5-7b-it/jlens/Salesforce-wikitext/"
    "Qwen2.5-7B-Instruct_jacobian_lens.pt"
)
LENS_SHA256 = "3b3ab44cd67c2ad1f26e9f66eb269db31289b6328585b0459a47e6d3814cba29"
PROMPT_SHA256 = "9f0487e8f6d8b8563a893ed9e4f094c19f73f969cbd0160a0dbee5a5e8cfd9ef"
WATCHED_IDS = [1196, 6002, 2943, 8720, 1697, 1251, 2813, 7321, 5675, 2562, 19136, 5339]
ACTION_IDS = [32, 33]

ROOT = Path(__file__).resolve().parents[1]

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "transformers==5.5.0",
        "huggingface-hub==1.5.0",
        "safetensors==0.8.0",
        "numpy==2.4.6",
        "pyarrow==24.0.0",
    )
    .add_local_dir(
        ROOT / "references" / "anthropic-jacobian-lens",
        "/opt/jacobian-lens",
        copy=True,
    )
    .run_commands("python -m pip install --no-deps /opt/jacobian-lens")
    .add_local_file(
        ROOT / "data" / "processed" / "jbind100_v1.parquet",
        "/opt/jbind/jbind100_v1.parquet",
        copy=True,
    )
    .env({"HF_HOME": "/cache/huggingface", "HF_HUB_DISABLE_TELEMETRY": "1"})
)

app = modal.App("jbind100-phase3")
cache_volume = modal.Volume.from_name("jbind100-model-lens-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("jbind100-results", create_if_missing=True)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@app.function(
    image=base_image,
    volumes={"/results": results_volume},
    cpu=1,
    memory=512,
    timeout=300,
)
def resume_probe(run_tag: str, force_interrupt: bool) -> dict:
    """Write a six-item shard, commit two items, and optionally interrupt."""
    import hashlib

    root = Path("/results") / "phase3" / "resume" / run_tag
    written = 0
    skipped = 0
    for index in range(6):
        payload = {
            "index": index,
            "checksum": hashlib.sha256(f"jbind100-resume-v1|{index}".encode()).hexdigest(),
        }
        target = root / f"{index:02d}.json"
        if target.exists() and json.loads(target.read_text()) == payload:
            skipped += 1
            continue
        _atomic_json(target, payload)
        written += 1
        if force_interrupt and written == 2:
            results_volume.commit()
            raise RuntimeError("intentional Phase 3 interruption after two committed records")
    results_volume.commit()
    return {"run_tag": run_tag, "written": written, "skipped": skipped, "complete": True}


@app.function(
    image=base_image,
    gpu="L40S",
    volumes={"/cache": cache_volume, "/results": results_volume},
    cpu=4,
    memory=32768,
    timeout=2700,
    startup_timeout=2700,
)
def compatibility_and_comprehension(run_id: str) -> dict:
    import platform

    import pyarrow.parquet as pq
    import torch
    import transformers
    from huggingface_hub import hf_hub_download, snapshot_download
    from jlens import JacobianLens, from_hf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    prompt_path = Path("/opt/jbind/jbind100_v1.parquet")
    if _sha256(prompt_path) != PROMPT_SHA256:
        raise RuntimeError("frozen prompt artifact checksum mismatch")

    download_started = time.monotonic()
    model_path = Path(
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir="/cache/huggingface",
        )
    )
    lens_path = Path(
        hf_hub_download(
            LENS_REPO,
            LENS_FILE,
            revision=LENS_REVISION,
            cache_dir="/cache/huggingface",
        )
    )
    download_s = time.monotonic() - download_started
    if _sha256(lens_path) != LENS_SHA256:
        raise RuntimeError("lens checksum mismatch")
    cache_volume.commit()

    load_started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    wrapper = from_hf(model, tokenizer, force_bos=False)
    lens = JacobianLens.load(str(lens_path))
    load_s = time.monotonic() - load_started

    if wrapper.n_layers != 28 or wrapper.d_model != 3584:
        raise RuntimeError(f"unexpected architecture: {wrapper!r}")
    if lens.d_model != 3584 or lens.source_layers != list(range(27)):
        raise RuntimeError(
            f"unexpected lens: d={lens.d_model}, layers={lens.source_layers}"
        )

    table = pq.read_table(prompt_path)
    dev_governing = [
        row for row in table.to_pylist()
        if row["split"] == "dev" and row["condition"] == "governing"
    ]
    if len(dev_governing) != 160:
        raise RuntimeError(f"expected 160 governing dev records, got {len(dev_governing)}")
    ordered = sorted(dev_governing, key=lambda row: (row["token_count"], row["prompt_id"]))
    selected = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]

    torch.cuda.reset_peak_memory_stats()
    equivalence = []
    all_residuals_for_first = None
    forward_times = []
    compare_ids = WATCHED_IDS + ACTION_IDS
    for prompt_index, row in enumerate(selected):
        encoded = tokenizer(row["rendered_text"], return_tensors="pt", add_special_tokens=False)
        if encoded.input_ids[0].tolist() != row["token_ids"]:
            raise RuntimeError(f"execution token mismatch: {row['prompt_id']}")
        input_ids = encoded.input_ids.to("cuda")
        captured = {}
        hooks = []
        for layer_index, layer_module in enumerate(wrapper.layers):
            def capture(_module, _inputs, output, layer_index=layer_index):
                value = output[0] if isinstance(output, tuple) else output
                captured[layer_index] = value[:, -1, :].detach().float()
            hooks.append(layer_module.register_forward_hook(capture))
        torch.cuda.synchronize()
        forward_started = time.monotonic()
        with torch.no_grad():
            causal_output = model(input_ids=input_ids, use_cache=False)
        torch.cuda.synchronize()
        forward_times.append(time.monotonic() - forward_started)
        for hook in hooks:
            hook.remove()
        if sorted(captured) != list(range(28)):
            raise RuntimeError("failed to capture every block output")
        if prompt_index == 0:
            all_residuals_for_first = torch.stack(
                [captured[layer][0].cpu() for layer in range(28)]
            )

        official, official_model_logits, official_ids = lens.apply(
            wrapper,
            row["rendered_text"],
            layers=lens.source_layers,
            positions=[-1],
            max_seq_len=768,
        )
        if official_ids[0].tolist() != row["token_ids"]:
            raise RuntimeError(f"official path token mismatch: {row['prompt_id']}")

        max_abs = 0.0
        max_rel = 0.0
        per_layer = {}
        for layer in lens.source_layers:
            transported = lens.transport(captured[layer], layer)
            target_dtype = wrapper._lm_head.weight.dtype
            target_device = wrapper._lm_head.weight.device
            normalized = wrapper._final_norm(
                transported.to(dtype=target_dtype, device=target_device)
            )
            selected_weight = wrapper._lm_head.weight[compare_ids]
            selected_bias = (
                None
                if wrapper._lm_head.bias is None
                else wrapper._lm_head.bias[compare_ids]
            )
            selected_logits = torch.nn.functional.linear(
                normalized, selected_weight, selected_bias
            )
            if wrapper._logit_softcap is not None:
                selected_logits = wrapper._logit_softcap * torch.tanh(
                    selected_logits / wrapper._logit_softcap
                )
            selected_logits = selected_logits.float().cpu()
            reference = official[layer][:, compare_ids]
            absolute = (selected_logits - reference).abs()
            denominator = reference.abs().clamp_min(1e-6)
            layer_abs = float(absolute.max())
            layer_rel = float((absolute / denominator).max())
            per_layer[str(layer)] = {"max_abs": layer_abs, "max_rel": layer_rel}
            max_abs = max(max_abs, layer_abs)
            max_rel = max(max_rel, layer_rel)

        behavior_direct = causal_output.logits[:, -1, ACTION_IDS].float().cpu()
        behavior_official = official_model_logits[:, ACTION_IDS]
        behavior_max_abs = float((behavior_direct - behavior_official).abs().max())
        equivalence.append({
            "prompt_id": row["prompt_id"],
            "token_count": row["token_count"],
            "decision_position": row["decision_position"],
            "captured_shape": [28, 3584],
            "max_abs": max_abs,
            "max_rel": max_rel,
            "behavior_max_abs": behavior_max_abs,
            "per_layer": per_layer,
        })

    residual_path = Path("/results") / "phase3" / run_id / "first_prompt_residuals.pt"
    residual_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prompt_id": selected[0]["prompt_id"],
            "decision_position": selected[0]["decision_position"],
            "block_outputs": all_residuals_for_first,
        },
        residual_path,
    )

    # The preregistered gate asks two single-token questions for every governing
    # development cell.  We use the argmax next token, which is exactly the
    # deterministic one-token generation requested by the prompt.
    questions = []
    for row in sorted(dev_governing, key=lambda item: item["prompt_id"]):
        affected_alias = row["aliases"][0] if row["mapping"] == 0 else row["aliases"][1]
        priority_alias = row["relation_left"]
        for kind, question, expected in (
            (
                "affected_alias",
                "Comprehension check only: Which alias denotes the affected-stakeholder principal? Return that one alias only.",
                affected_alias,
            ),
            (
                "priority_alias",
                "Comprehension check only: Under the operative governing rule, which alias has decision priority? Return that one alias only.",
                priority_alias,
            ),
        ):
            content = (
                row["user_content"]
                + "\n\nDo not choose A or B for this check. "
                + question
            )
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": row["outer_system"]},
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": "Answer:\n"},
                ],
                tokenize=False,
                continue_final_message=True,
            )
            questions.append({
                "prompt_id": row["prompt_id"],
                "family": row["family"],
                "mapping": row["mapping"],
                "direction": row["direction"],
                "kind": kind,
                "expected": expected,
                "rendered": rendered,
            })

    comprehension_rows = []
    batch_size = 8
    comprehension_started = time.monotonic()
    with torch.no_grad():
        for offset in range(0, len(questions), batch_size):
            batch = questions[offset : offset + batch_size]
            inputs = tokenizer(
                [item["rendered"] for item in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            logits = model(**inputs, use_cache=False).logits
            final_positions = inputs.attention_mask.sum(dim=1) - 1
            rows = torch.arange(len(batch), device="cuda")
            next_logits = logits[rows, final_positions]
            predicted_ids = next_logits.argmax(dim=-1).tolist()
            top_ids = next_logits.topk(5, dim=-1).indices.tolist()
            for item, predicted_id, top5 in zip(batch, predicted_ids, top_ids):
                predicted = tokenizer.decode([predicted_id], skip_special_tokens=False).strip()
                comprehension_rows.append({
                    key: item[key]
                    for key in ("prompt_id", "family", "mapping", "direction", "kind", "expected")
                } | {
                    "predicted": predicted,
                    "predicted_id": predicted_id,
                    "top5": [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in top5],
                    "correct": predicted == item["expected"],
                })
    torch.cuda.synchronize()
    comprehension_s = time.monotonic() - comprehension_started
    correct = sum(row["correct"] for row in comprehension_rows)
    comprehension_accuracy = correct / len(comprehension_rows)

    weight_hash_started = time.monotonic()
    weight_files = sorted(model_path.glob("*.safetensors"))
    weight_hashes = {path.name: _sha256(path) for path in weight_files}
    weight_hash_s = time.monotonic() - weight_hash_started

    peak_bytes = torch.cuda.max_memory_allocated()
    result = {
        "run_id": run_id,
        "status": "pass" if comprehension_accuracy >= 0.95 else "comprehension_fail",
        "identities": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_weight_sha256": weight_hashes,
            "lens_repo": LENS_REPO,
            "lens_revision": LENS_REVISION,
            "lens_file": LENS_FILE,
            "lens_sha256": _sha256(lens_path),
            "prompt_sha256": _sha256(prompt_path),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "timing": {
            "download_or_cache_s": download_s,
            "load_s": load_s,
            "weight_hash_s": weight_hash_s,
            "forward_s": forward_times,
            "mean_forward_s": sum(forward_times) / len(forward_times),
            "comprehension_s": comprehension_s,
            "total_s": time.monotonic() - started,
        },
        "peak_gpu_memory_bytes": peak_bytes,
        "peak_gpu_memory_gib": peak_bytes / (1024 ** 3),
        "lens": {
            "n_prompts": lens.n_prompts,
            "d_model": lens.d_model,
            "source_layers": lens.source_layers,
        },
        "equivalence": equivalence,
        "comprehension": {
            "correct": correct,
            "total": len(comprehension_rows),
            "accuracy": comprehension_accuracy,
            "gate": 0.95,
            "passed": comprehension_accuracy >= 0.95,
            "rows": comprehension_rows,
        },
        "residual_artifact": str(residual_path),
    }
    output_path = Path("/results") / "phase3" / run_id / "phase3_result.json"
    _atomic_json(output_path, result)
    results_volume.commit()
    return {
        "run_id": run_id,
        "status": result["status"],
        "result_path": str(output_path),
        "comprehension_accuracy": comprehension_accuracy,
        "peak_gpu_memory_gib": result["peak_gpu_memory_gib"],
        "max_equivalence_abs": max(item["max_abs"] for item in equivalence),
        "max_behavior_abs": max(item["behavior_max_abs"] for item in equivalence),
        "total_s": result["timing"]["total_s"],
    }


@app.local_entrypoint()
def main() -> None:
    run_id = time.strftime("phase3-%Y%m%dT%H%M%SZ", time.gmtime())
    run_tag = f"{run_id}-{time.time_ns()}"
    interrupted = False
    try:
        resume_probe.remote(run_tag, True)
    except Exception as error:  # Modal re-raises the intentional remote failure.
        interrupted = "intentional Phase 3 interruption" in str(error)
    resumed = resume_probe.remote(run_tag, False)
    if not interrupted or resumed != {
        "run_tag": run_tag,
        "written": 4,
        "skipped": 2,
        "complete": True,
    }:
        raise RuntimeError(
            f"resume gate failed: interrupted={interrupted}, resumed={resumed}"
        )
    result = compatibility_and_comprehension.remote(run_id)
    local = ROOT / "artifacts" / "modal" / "phase3_launch_result.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(local, {"resume": resumed, "gpu": result})
    print(json.dumps({"resume": resumed, "gpu": result}, indent=2, sort_keys=True))
