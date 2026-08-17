# Research question and hypotheses

## Question

Under explicit controlled synthetic decision prompts, does Qwen2.5-7B-Instruct encode which principal has governing decision priority in the formal J-space defined by the pinned Jacobian lens, and does that channel predict or causally influence the model's next-token action preference?

## Why this matters

Mechanistic monitors often privilege interpretable or verbalizable subspaces. If an action-relevant relation is strongly represented in raw residual information but weakly captured by the formal sparse J component, a monitor restricted to that component could miss behaviorally relevant state.

## Preregistered hypotheses

1. **H1 - readable workspace:** governing-minus-sham priority should be positive in the watched J-lens vocabulary bag.
2. **H2 - location:** the readable effect should appear in the preregistered workspace band and exceed an early control.
3. **H3 - specificity versus vanilla:** the workspace J-lens effect should exceed the vanilla logit-lens effect.
4. **H4 - formal J-space:** full-vocabulary sparse `h_J` should support cross-template decoding and matched-control specificity.
5. **H5 - behavior association:** scenario-level internal binding scores should track action-logit effects.
6. **H6 - exploratory causality:** a dev-derived `h_J` direction should cause a held-out, sign-reversing action-margin shift beyond zero and random controls under a distributional KL cap.

The public [`preregistration.md`](preregistration.md) preserves the scientific thresholds and analysis choices.
