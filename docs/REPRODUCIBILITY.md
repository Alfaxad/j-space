# Reproducibility guide

## Levels of reproduction

1. **Local algorithm checks:** install `requirements.txt` and run `pytest -q tests/test_sparse_pursuit.py`.
2. **Prompt reconstruction:** download the pinned public dataset and tokenizer, then run `src/build_dataset.py` and `src/validate_prompts.py`.
3. **Model collection:** clone the Apache-2.0 Anthropic Jacobian-lens repository under `references/anthropic-jacobian-lens`, prepare the generated prompt parquet, authenticate Modal and Hugging Face, and run the phase harnesses in order.
4. **Analysis:** restore checksum-verified raw shards at the paths expected by the analysis scripts, then run confirmatory, formal-channel, and causal analyses.

## Environment

- Local analysis: Python 3.12; exact package versions in `environment.lock`.
- GPU collection: one NVIDIA L40S image; exact versions in `modal_environment.lock`.
- Full-vocabulary dictionary: 151,643 normalized base-tokenizer rows.

## Prompt reconstruction

```bash
python src/build_dataset.py   --source data/raw/blackbox-project/data/eval_yes_no.parquet   --tokenizer data/raw/qwen2.5-7b-instruct   --output data/processed/jbind100_v1.parquet

python src/validate_prompts.py   --artifact data/processed/jbind100_v1.parquet   --tokenizer data/raw/qwen2.5-7b-instruct
```

The frozen pilot prompt artifact hash was `9f0487e8f6d8b8563a893ed9e4f094c19f73f969cbd0160a0dbee5a5e8cfd9ef`.

## Analysis commands

```bash
PYTHONPATH=. MPLCONFIGDIR=/tmp/jspace-mpl python src/analyze_confirmatory.py
PYTHONPATH=. MPLCONFIGDIR=/tmp/jspace-mpl python src/analyze_formal_channels.py
PYTHONPATH=. MPLCONFIGDIR=/tmp/jspace-mpl python src/analyze_causal.py
PYTHONPATH=. MPLCONFIGDIR=/tmp/jspace-mpl python src/build_final_figures.py
```

## Raw artifacts

Large model-output and tensor shards are not committed to Git. Their immutable aggregate input hashes are recorded in `reports/technical_report.md` and `artifacts/results/results.json`. Reproducing the exact aggregate files requires rerunning collection or obtaining the private shards from the project owner under compatible model, dataset, and safety terms.

## Replication reserve

The 100 reserved scenario IDs are deliberately not published. Releasing them would weaken the independence of a future confirmatory replication.

## Public release integrity

After rebuilding public artifacts, regenerate the release inventory with:

```bash
python scripts/build_public_manifest.py
```

The manifest intentionally excludes itself and Git metadata; every other published file is SHA-256 hashed.
