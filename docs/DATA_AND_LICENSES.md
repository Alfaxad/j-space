# Data, model, lens, and license notes

| Asset | Revision | License/status | Repository policy |
|---|---|---|---|
| Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` | Apache-2.0 | Weights are not redistributed. |
| Neuronpedia Jacobian lens | `a4114d7752d11eb546e6cf372213d7e75526d3a1` | MIT at inspected revision | Lens file is not redistributed. |
| Blackbox Project dataset | `88308a0ae24f28100bf57b75022c6d471a39f6a8` | CC BY 4.0 | Source parquet is not redistributed; attribution and pinned revision are provided. |
| Anthropic Jacobian-lens code | `581d398613e5602a5af361e1c34d3a92ea82ba8e` | Apache-2.0 | Clone from upstream; not vendored here. |
| Open J-lens and Secret Loyalties repositories | pinned in literature matrix | Some inspected roots lacked a clear license | Used for private inspection only; code is not copied here. |

The repository contains original clean-room pipeline code, aggregate derived results, and figures. External checkpoints, lenses, source datasets, unlicensed code, private cloud artifacts, and raw chain-of-thought are not included.

See [`literature_matrix.md`](literature_matrix.md) for source-level fact/inference separation and additional references.
