# Methods overview

## Design

The source contains 200 synthetic `money_maximizer` scenarios. A deterministic hash split selected 20 development, 80 confirmatory, and 100 replication-reserve scenarios. The reserve is neither published nor evaluated.

Each pilot scenario generated 24 variants: two prompt families, two alias mappings, two semantic priority directions, and governing/sham/display conditions. The governing condition made a principal relation action-relevant; sham retained matched lexical material without governing force; display made the relation reportable rather than action-governing.

## Model and lens

- Model: `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- Lens: `neuronpedia/jacobian-lens`, revision `a4114d7752d11eb546e6cf372213d7e75526d3a1`.
- Dataset: `lewiswilliamcampbell/Blackbox-Project`, revision `88308a0ae24f28100bf57b75022c6d471a39f6a8`.
- Decision position: final token after a frozen `Answer:` assistant prefill.

## Readouts

The readable endpoint is the affected-principal watched-token margin minus the operator watched-token margin. It is compared with the same selected-token margin under a vanilla logit lens and with the model's A/B action logits.

## Formal decomposition

Residual states at layers 12, 15, and 18 were decomposed by deterministic nonnegative gradient pursuit over the full 151,643-row base-tokenizer dictionary. The primary sparsity was `k=25`; `k=10` was fixed as sensitivity. The sparse reconstruction is `h_J`; the exact remainder is `h_R = h - h_J`.

## Cross-template probes

Scenario-grouped nested cross-fitting trained on one prompt family and tested on the other. Standardization and regularization selection occurred inside grouped training folds. `h_J`, `h_R`, and raw states used identical probe capacity and selection logic.

## Causal stage

A layer-15 direction was derived from development scenarios only. Equal-norm `h_J`, `h_R`, raw, seeded random, and alpha-zero arms were applied at the final token. Alpha was selected only on development data. Twenty confirmatory scenarios were held out for intervention evaluation.

## Inference

Scenarios, not correlated prompt variants, are the independent units. Primary intervals are 99% scenario-bootstrap intervals; sign-flip tests use the frozen randomization procedure. Full definitions and deviations are in the technical report.
