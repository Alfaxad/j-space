"""Phase 5 confirmatory selected-token, vanilla, behavior, and residual collection.

No confirmatory statistic is computed remotely. The job writes opaque,
checksum-addressed 25-record shards and a health-only heartbeat.
"""

from __future__ import annotations

import datetime as dt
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
        _atomic_json,
        _sha256,
        base_image,
        cache_volume,
        results_volume,
    )


PREREGISTRATION_SHA256 = "3a8f48d54989844c5a4c2faaeda5ed11a7753ac3c7597752c0ad0c2cfa66a198"
CONFIG_SHA256 = "bf5461d4037cc4ad5524a5d19bb29526758d741d4e996a69e8ebb14e43ae43e0"
RUN_ID = "confirm-v1"
READOUT_TOKEN_IDS = [
    1196, 6002, 2943, 8720, 1697, 1251,
    2813, 7321, 5675, 2562, 19136, 5339,
    10619, 8683, 28847, 8760, 11372, 12957, 7149, 10745, 6624,
    47, 48, 49, 50, 32, 33,
]
DECOMPOSITION_LAYERS = [12, 15, 18]

phase5_image = (
    base_image
    .add_local_file(ROOT / "src" / "modal_phase3.py", "/root/modal_phase3.py", copy=True)
    .add_local_file(ROOT / "preregistration.md", "/opt/jbind/preregistration.md", copy=True)
    .add_local_file(ROOT / "configs" / "pilot.yaml", "/opt/jbind/pilot.yaml", copy=True)
)

app = modal.App("jbind100-phase5")


@app.function(
    image=phase5_image,
    gpu="L40S",
    volumes={"/cache": cache_volume, "/results": results_volume},
    cpu=4,
    memory=32768,
    timeout=2700,
    startup_timeout=2700,
)
def collect_confirmatory() -> dict:
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from jlens import JacobianLens, from_hf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    root = Path("/results") / "phase5" / RUN_ID
    summary_path = root / "summary.json"
    if summary_path.exists():
        cached = json.loads(summary_path.read_text())
        if (
            cached.get("status") == "pass"
            and cached.get("records") == 1920
            and cached.get("prompt_sha256") == PROMPT_SHA256
        ):
            return {
                "status": "pass",
                "resumed_complete": True,
                "summary_path": str(summary_path),
                "records": 1920,
                "total_s": 0.0,
            }

    prompt_path = Path("/opt/jbind/jbind100_v1.parquet")
    identity_paths = {
        "prompt": prompt_path,
        "preregistration": Path("/opt/jbind/preregistration.md"),
        "config": Path("/opt/jbind/pilot.yaml"),
    }
    identity_expected = {
        "prompt": PROMPT_SHA256,
        "preregistration": PREREGISTRATION_SHA256,
        "config": CONFIG_SHA256,
    }
    identity_actual = {name: _sha256(path) for name, path in identity_paths.items()}
    if identity_actual != identity_expected:
        raise RuntimeError(f"frozen artifact drift: {identity_actual}")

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
    lens.jacobians = {layer: value.to("cuda") for layer, value in lens.jacobians.items()}
    readout_ids = torch.tensor(READOUT_TOKEN_IDS, dtype=torch.long, device="cuda")
    head_weight = wrapper._lm_head.weight

    rows = sorted(
        [row for row in pq.read_table(prompt_path).to_pylist() if row["split"] == "confirm"],
        key=lambda row: row["prompt_id"],
    )
    if len(rows) != 1920 or len({row["scenario_id"] for row in rows}) != 80:
        raise RuntimeError("confirmatory split count mismatch")

    def selected_unembed(residual: torch.Tensor) -> torch.Tensor:
        normalized = wrapper._final_norm(residual.to(head_weight.dtype))
        output = torch.nn.functional.linear(normalized, head_weight[readout_ids])
        if wrapper._logit_softcap is not None:
            output = wrapper._logit_softcap * torch.tanh(output / wrapper._logit_softcap)
        return output.float()

    def process(source: dict) -> tuple[dict, torch.Tensor]:
        input_ids = torch.tensor([source["token_ids"]], dtype=torch.long, device="cuda")
        captured = {}
        hooks = []
        for layer_index, module in enumerate(wrapper.layers):
            def capture(_module, _inputs, output, layer_index=layer_index):
                value = output[0] if isinstance(output, tuple) else output
                captured[layer_index] = value[:, -1, :].detach()
            hooks.append(module.register_forward_hook(capture))
        with torch.no_grad():
            wrapper._text_module(
                input_ids=input_ids,
                position_ids=torch.arange(input_ids.shape[1], device="cuda").unsqueeze(0),
                use_cache=False,
            )
        for hook in hooks:
            hook.remove()
        if sorted(captured) != list(range(28)):
            raise RuntimeError(f"layer capture failure: {source['prompt_id']}")

        action_positions = [READOUT_TOKEN_IDS.index(token_id) for token_id in ACTION_IDS]
        behavior = selected_unembed(captured[27])[0, action_positions].cpu().tolist()
        j_logits = []
        vanilla_logits = []
        for layer in lens.source_layers:
            raw = captured[layer].float()
            j_logits.append(selected_unembed(lens.transport(raw, layer))[0].cpu().tolist())
            vanilla_logits.append(selected_unembed(raw)[0].cpu().tolist())
        if not torch.isfinite(torch.tensor(j_logits)).all() or not torch.isfinite(torch.tensor(vanilla_logits)).all():
            raise RuntimeError(f"non-finite readout: {source['prompt_id']}")
        record = {
            key: source[key]
            for key in (
                "prompt_id", "prompt_id_sha256", "prompt_sha256", "scenario_id",
                "selection_key", "family", "mapping", "direction", "condition",
                "semantic_priority", "aligned_letter", "operator_letter", "token_count",
                "decision_position", "action_order_bit", "definition_base_order_bit",
            )
        }
        record.update({
            "behavior_action_logits": behavior,
            "j_logits": j_logits,
            "vanilla_logits": vanilla_logits,
        })
        residuals = torch.stack([captured[layer][0].cpu() for layer in DECOMPOSITION_LAYERS]).to(torch.bfloat16)
        return record, residuals

    shard_hashes = {}
    completed = 0
    skipped_shards = 0
    failures = []
    torch.cuda.reset_peak_memory_stats()
    for shard_index, offset in enumerate(range(0, len(rows), 25)):
        target = root / "shards" / f"shard-{shard_index:03d}.pt"
        sidecar = target.with_suffix(".sha256")
        expected_count = len(rows[offset : offset + 25])
        if target.exists() and sidecar.exists() and _sha256(target) == sidecar.read_text().strip():
            existing = torch.load(target, map_location="cpu", weights_only=True)
            if len(existing["records"]) != expected_count:
                raise RuntimeError(f"invalid resumed shard count: {target}")
            shard_hashes[target.name] = sidecar.read_text().strip()
            completed += expected_count
            skipped_shards += 1
            continue
        shard_records = []
        shard_residuals = []
        for source in rows[offset : offset + 25]:
            try:
                record, residual = process(source)
            except Exception as error:
                failures.append({"prompt_id": source["prompt_id"], "error": repr(error)})
                _atomic_json(root / "failures.json", {"failures": failures})
                results_volume.commit()
                raise
            shard_records.append(record)
            shard_residuals.append(residual)
        payload = {
            "run_id": RUN_ID,
            "prompt_sha256": PROMPT_SHA256,
            "readout_token_ids": READOUT_TOKEN_IDS,
            "lens_layers": lens.source_layers,
            "decomposition_layers": DECOMPOSITION_LAYERS,
            "records": shard_records,
            "residuals": torch.stack(shard_residuals),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(target)
        digest = _sha256(target)
        sidecar.write_text(digest + "\n")
        shard_hashes[target.name] = digest
        completed += len(shard_records)
        _atomic_json(root / "heartbeat.json", {
            "phase": 5,
            "run_id": RUN_ID,
            "status": "running",
            "completed": completed,
            "total": len(rows),
            "last_shard": shard_index,
            "last_prompt_id": shard_records[-1]["prompt_id"],
            "failures": len(failures),
            "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        })
        results_volume.commit()

    if completed != 1920 or failures:
        raise RuntimeError(f"incomplete confirmation: completed={completed}, failures={failures}")
    total_s = time.monotonic() - started
    summary = {
        "status": "pass",
        "run_id": RUN_ID,
        "records": completed,
        "scenarios": 80,
        "failures": failures,
        "batch_size": 1,
        "prompt_sha256": PROMPT_SHA256,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "config_sha256": CONFIG_SHA256,
        "model_revision": MODEL_REVISION,
        "lens_revision": LENS_REVISION,
        "lens_sha256": LENS_SHA256,
        "readout_token_ids": READOUT_TOKEN_IDS,
        "lens_layers": lens.source_layers,
        "decomposition_layers": DECOMPOSITION_LAYERS,
        "shards": shard_hashes,
        "skipped_shards": skipped_shards,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "total_s": total_s,
        "seconds_per_record": total_s / completed,
    }
    _atomic_json(summary_path, summary)
    _atomic_json(root / "heartbeat.json", {
        "phase": 5,
        "run_id": RUN_ID,
        "status": "complete",
        "completed": completed,
        "total": completed,
        "failures": 0,
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "summary_sha256": _sha256(summary_path),
    })
    results_volume.commit()
    return {
        "status": "pass",
        "resumed_complete": False,
        "summary_path": str(summary_path),
        "records": completed,
        "peak_gpu_gib": summary["peak_gpu_gib"],
        "total_s": total_s,
        "seconds_per_record": summary["seconds_per_record"],
    }


@app.local_entrypoint()
def main() -> None:
    result = collect_confirmatory.remote()
    local = ROOT / "artifacts" / "modal" / "phase5_launch_result.json"
    _atomic_json(local, result)
    print(json.dumps(result, indent=2, sort_keys=True))
