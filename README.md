# J-Space: testing principal-role binding inside and outside a Jacobian-defined subspace

J-Space is a preregistered interpretability pilot asking where a model represents a controlled relational fact: **which of two principals should govern a decision?** The study compares a readable Jacobian-lens bag, formal sparse J-space (`h_J`), the non-J remainder (`h_R`), raw residual states, a vanilla logit lens, and held-out causal interventions.

> The strongest result is not that formal J-space represents loyalty. It is that a controlled, action-relevant relational signal can remain substantially stronger outside the tested sparse J channel.

## What this repository contains

- [`reports/technical_report.md`](reports/technical_report.md): full research question, methods, results, deviations, interpretation, and references.
- [`docs/`](docs): preregistration, methods, result guide, limitations, provenance, data licenses, and reproducibility instructions.
- [`src/`](src): deterministic prompt construction, validation, Modal collection harnesses, sparse pursuit, analysis, and figure generation.
- [`artifacts/results/`](artifacts/results): machine-readable aggregate outcomes.
- [`artifacts/tables/`](artifacts/tables): confirmatory and causal result tables.
- [`artifacts/figures/`](artifacts/figures): five scientific figure families in PNG and PDF.
- [`tests/`](tests): deterministic sparse-pursuit and data/prompt invariant tests.
- [`artifacts/manifests/public_manifest.json`](artifacts/manifests/public_manifest.json): SHA-256 hashes for every published release file.

No credentials, private cloud state, raw model weights, fitted lens weights, private tensor shards, or untouched replication IDs are committed.

## Research question

Under explicit controlled synthetic decision prompts, does Qwen2.5-7B-Instruct encode governing-principal priority in the formal J-space defined by a pinned Jacobian lens, and does that channel predict or causally influence the next-token action preference?

The design uses matched governing, sham, and display conditions; semantic role reversal; two prompt families; balanced alias mappings; scenario-grouped inference; and a held-out intervention stage.

## Main findings

| Test | Result | Interpretation |
|---|---:|---|
| Readable J-lens workspace DID | 0.0191; 99% CI [0.0168, 0.0216] | Robustly readable under the explicit controlled prompt. |
| Vanilla workspace DID | 0.0688 | The readable J-lens did not outperform a simpler logit lens. |
| Formal `h_J` cross-template AUC | 0.6127 | Failed the preregistered formal-channel criterion. |
| Non-J `h_R` / raw AUC | 0.8104 / 0.8159 | Strong signal outside the tested sparse J component. |
| Held-out `h_J` causal shift | 0.0180; CI crosses zero | No reliable formal-J causal effect. |
| Held-out `h_R` / raw causal shift | 0.1930 / 0.1641 | Both 99% intervals exclude zero; no hard A/B choice flipped. |

These findings support a **narrow monitoring-blind-spot hypothesis**, not a general claim that J-space lacks relational information or that the model has real-world loyalty.

![Formal and non-J channel performance](artifacts/figures/final_channel_performance.png)

## Experimental pipeline

```mermaid
flowchart LR
    A["Pinned public scenarios"] --> B["20 development / 80 confirmatory"]
    B --> C["24 matched prompt variants per scenario"]
    C --> D["J-lens and vanilla readouts"]
    D --> E["Full-vocabulary sparse decomposition"]
    E --> F["Grouped cross-template probes"]
    F --> G["Dev-locked held-out causal arms"]
    G --> H["Scenario-level inference and sensitivity checks"]
```

An additional 100-scenario replication reserve was frozen but is not published or evaluated here.

## Reproduce the public checks

Python 3.12 is recommended.

```bash
git clone https://github.com/Alfaxad/j-space.git
cd j-space
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q tests/test_sparse_pursuit.py
python scripts/build_public_manifest.py
```

The data/prompt invariant tests skip until the pinned upstream dataset and tokenizer are restored at the documented paths.

To rebuild prompts and run the full pipeline, follow [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Model inference requires authorized access to the pinned public model and lens plus a GPU environment. Large raw tensors are not stored in Git; immutable input hashes are reported so independent runs can be compared.

## Project structure

```text
j-space/
├── artifacts/
│   ├── figures/              # Scientific plots in PNG/PDF
│   ├── manifests/            # Public release hashes
│   ├── results/              # Machine-readable aggregate results
│   └── tables/               # Confirmatory and causal tables
├── configs/                  # Frozen scientific configuration
├── docs/                     # Research and reproduction documentation
├── reports/                  # Public technical report in MD/DOCX/PDF
├── scripts/                  # Report-building utilities
├── src/                      # Dataset, collection, analysis, and figure code
├── tests/                    # Deterministic unit and invariant tests
├── CITATION.cff
├── LICENSE
└── README.md
```

## Scope and responsible interpretation

This is a synthetic next-token study on one base instruction model and one public lens. Every prompt exceeds the lens fitting context, the historical model revision used to fit the lens is unavailable, formal `h_J` is sensitive to sparsity, the causal set contains 20 scenarios, and no intervention changed the selected A/B action. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## How Codex assisted

Codex assisted with literature verification, deterministic harness implementation, Modal execution, artifact validation, statistical analysis, figure production, and documentation. The repository preserves preregistered thresholds, null results, corrective deviations, and limitations so the evidence can be reviewed independently.

## License and upstream assets

Original repository code and documentation are released under the [MIT + No Claude (MITNC-1.0)](LICENSE). Upstream model, lens, dataset, and inspected repositories remain under their own licenses and are not redistributed here. See [`docs/DATA_AND_LICENSES.md`](docs/DATA_AND_LICENSES.md).
