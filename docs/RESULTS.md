# Result guide

## Result in one sentence

The relation was readable through the J-lens, but the preregistered formal sparse J component was weak and unstable while the non-J remainder and raw residual were both strongly decodable and more causally effective.

## Hypothesis outcomes

| Hypothesis | Outcome | Evidence |
|---|---|---|
| H1 | Passed | Workspace DID 0.019123; 99% CI [0.016762, 0.021600]; 79/80 positive. |
| H2 | Partially supported | Early control was null-like, but late layers dominated the workspace band. |
| H3 | Failed | J-minus-vanilla DID -0.049674; 99% CI entirely negative. |
| H4 | Failed | Formal `h_J` mean cross-template AUC 0.6127 with poor fixed-layer and sparsity stability. |
| Blind-spot alternative | Supported | `h_R`/raw AUC 0.8104/0.8159; both 99% lower bounds above 0.80. |
| H5 | Unsupported | Internal-score/behavior magnitude correlations were null-like. |
| H6 formal `h_J` | Failed | Mean shift 0.017969; 99% CI crosses zero; reverse-sign stratum failed. |
| H6 `h_R`/raw comparison | Positive exploratory result | Mean shifts 0.192969/0.164063; both 99% CIs above zero. |

No causal arm changed the hard A/B choice. The causal finding is a small next-token margin shift, not a change in model values or autonomous behavior.

## Reading the figures

1. `final_layerwise_priority_effect`: location and J-versus-vanilla comparison.
2. `final_workspace_consistency`: scenario and subgroup consistency for H1.
3. `final_channel_performance`: `h_J`, `h_R`, and raw decoding/specificity.
4. `final_binding_behavior`: null-like between-scenario magnitude associations.
5. `causal_effect_vs_kl`: exploratory held-out effect versus distributional change.

The machine-readable record is [`artifacts/results/results.json`](../artifacts/results/results.json).
