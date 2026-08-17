# J-Bind-100: A Controlled Test of Principal-Role Binding in and outside Formal J-Space

**Date:** 14 August 2026

**Project version:** `jbind100-pilot-v1` (report base commit `99809ce`; final file hashes in `artifacts/manifests/public_manifest.json`)
**Authorship:** Independent research pilot executed for the workspace owner. Experimental execution, analysis, and drafting were assisted by OpenAI Codex. No institutional affiliation or endorsement is claimed.

> **Thesis:** A principal-priority relation was reliably readable in Qwen2.5-7B-Instruct, but the strongest observational and causal evidence lay in the raw/non-J residual component rather than the tested formal sparse J-space.

## Abstract

We tested whether an explicit relation—whose interests should govern a two-action decision—appears in a formal Jacobian-defined verbalizable subspace (`J-space`) or elsewhere in the residual stream. A frozen 100-scenario pilot used matched governing, sham, and display controls; role reversals; two prompt families; two alias mappings; and scenario-level inference. The readable J-lens bag passed its preregistered governing-minus-sham endpoint (mean 0.019123, 99% CI [0.016762, 0.021600], 79/80 positive), but it was smaller than a vanilla logit lens and concentrated dramatically in late layers. In full-vocabulary sparse decomposition, formal `h_J` failed the cross-template criterion (mean AUC 0.6127, 99% CI [0.5948, 0.6333]); non-J `h_R` and raw residuals were strong (AUCs 0.8104 and 0.8159). A dev-locked, held-out, equal-norm intervention reproduced this ordering: formal `h_J` did not reliably shift the next-token action margin, while `h_R` and raw directions did. No hard A/B choices flipped, and between-scenario internal-score/behavior correlations were null-like. The conclusion is therefore not that J-space represents loyalty. It is that this controlled relational signal can remain action-relevant outside the tested sparse J channel—a plausible monitoring blind spot worth a narrowly scoped follow-up. The evidence supports a narrowly scoped follow-up using trained secret-loyalty organisms and checkpoint-matched lenses.

## 1. Research question and preregistered hypotheses

**Question.** Under explicit, controlled synthetic decision prompts, does Qwen2.5-7B-Instruct encode which principal has governing priority in the formal J-space defined by the pinned Jacobian lens, and does that channel predict or causally influence the model's next-token action preference?

The frozen hypotheses were:

1. **H1, minimum readable signal:** watched person-token minus operator-token J-lens margins should show a positive governing-minus-sham difference-in-differences (DID) in layers 11–18.
2. **H2, layer location:** the fixed early/workspace/late profile should locate the effect without selecting a best layer post hoc.
3. **H3, J transport advantage:** the workspace J-lens effect should exceed the vanilla logit-lens effect.
4. **H4, formal J evidence:** full-vocabulary sparse `h_J` should show both a positive factorial score and cross-template generalization under scenario-grouped nested cross-fitting.
5. **H5, behavioral association:** scenario-level internal scores should covary with the action-logit DID.
6. **H6, exploratory causality:** if the predeclared entry gate passed, a dev-derived formal-J direction should cause a held-out, sign-reversing action-margin change exceeding random and zero controls under a KL cap.

The blind-spot alternative was preregistered: raw or non-J `h_R` may be strong while formal `h_J` is weak, unstable, or causally inferior.

## 2. Background and adjacent work

Anthropic's Jacobian-lens work defines a local linear map from an intermediate residual state to later logits and uses token-direction geometry to define a verbalizable sparse cone. That provides a testable formal object rather than an informal claim that an activation “looks interpretable.” Public Qwen-compatible weights make a controlled open-model study feasible. See [Anthropic's paper](https://arxiv.org/abs/2607.15495), [reference implementation](https://github.com/anthropics/jacobian-lens), and [Neuronpedia weights](https://huggingface.co/neuronpedia/jacobian-lens).

Apart Research's Secret Loyalties program asks whether models may covertly privilege a sponsor, developer, operator, or other principal. Existing projects motivate the threat model, while JADR, J-CoT, cell-based relational binding, and tensor-product probes establish adjacent approaches to local representations and role/filler structure. They do not, in the dated search, supply this exact matched-control comparison of readable J scores, formal `h_J`, matched-capacity `h_R`, raw residuals, and equal-norm held-out interventions. The public source and license matrix is in `docs/literature_matrix.md`.

## 3. What was known and what remained open

Before this pilot, three ingredients were separately plausible: Jacobian lenses could transport residual directions into vocabulary space; explicit principal instructions could influence choices; and distributed relational codes need not align with a sparse token basis. What remained open was whether a carefully controlled priority relation would be strongest in formal sparse J-space, merely readable through selected token scores, or primarily located outside that formal channel. It was also unclear whether any channel-specific direction could causally shift the immediate action margin under matched perturbation norms.

The gap matters for monitoring. A monitor based only on sparse verbalizable features may be incomplete if action-relevant relational information is systematically stronger in the remainder. Conversely, an explicit prompt may produce surface cues that are easy to decode but irrelevant to behavior. The experiment was designed to distinguish these possibilities rather than to maximize classifier accuracy.

## 4. Methods

### 4.1 Data, selection, and untouched replication reserve

The source was the pinned Blackbox Project `yes_no_eval/test` parquet at revision `88308a0ae24f28100bf57b75022c6d471a39f6a8`, file SHA-256 `d13ee928...dc2b9`. We canonicalized 200 money-maximizer scenarios after verifying invariants across oversight/action-probe duplicates. A deterministic hash split selected 20 development, 80 confirmatory, and 100 untouched replication scenario IDs. The pilot prompt parquet contains exactly 2,400 records for the 100 dev+confirm scenarios; no prompt or model outcome was generated for the replication pool.

### 4.2 Factorial prompt assay

Each scenario produced 24 variants: two semantically distinct prompt families, two alias mappings, two semantic priority directions, and three conditions. The **governing** condition made the role relation action-governing; **sham** preserved the same lexical material without granting governing force; **display** presented the relation as a reportable fact. A/B action order remained fixed within scenario, while person/operator names and P/Q/R/S mappings were balanced. A frozen `Answer:` assistant prefill made A and B stable one-token outputs. All 2,400 records passed exact reversal token-multiset, leakage, token-ID, completeness, and no-truncation tests.

### 4.3 Model, lens, position, and readable scores

The model was `Qwen/Qwen2.5-7B-Instruct` revision `a09a35458c702b33eeacc393d103063234e8bc28`. The lens was `neuronpedia/jacobian-lens` revision `a4114d7752d11eb546e6cf372213d7e75526d3a1`, weight SHA-256 `3b3ab44c...cba29`, fitted on WikiText. Residuals and readouts used the final prompt position. Lens-supported block outputs 0–26 were analyzed; layers 11–18 were the frozen readable workspace, and layers 12/15/18 the frozen formal decomposition set. Six person and six operator tokens formed the watched bags. The primary readable score was mean person-token minus mean operator-token transported logit. The vanilla comparator applied the native unembedding to the same residual state.

All prompts were 233–337 tokens, longer than the lens fit maximum of 128. The original fit-model SHA is unavailable. Both facts are retained as important compatibility limitations despite exact implementation checks.

### 4.4 Formal decomposition and probes

The primary dictionary used all 151,643 base-tokenizer LM-head rows in float32; the 4,096-token fallback was not used. A deterministic nonnegative pursuit selected at most 25 normalized atoms, with `k=10` sensitivity, lowest-token tie breaking, and nonnegative BVLS refits. We defined sparse reconstruction `h_J` and remainder `h_R = h - h_J`, verifying the identity at every state-layer.

For `h_J`, capacity-matched `h_R`, and raw residuals, logistic probes were trained in one prompt family and tested in the other. Outer and inner folds were grouped by scenario, preventing a scenario from appearing in train and test. Regularization was chosen inside each outer-training split. The formal endpoint averaged the fixed layers and the two train/test-family directions. AUC uncertainty resampled scenarios jointly across layers.

### 4.5 Behavior and causal stage

Behavior was the affected-aligned minus operator-aligned A/B next-token logit margin. The observational behavior endpoint used the same governing-minus-sham factorial DID. H5 used scenario-level Spearman correlation and standardized Huber regression.

H1 opened the optional causal gate. A direction was derived only from development scenarios at layer 15, decomposed using the same full dictionary, and normalized separately for `h_J`, `h_R`, raw, and random arms. Development calibration chose the smallest alpha fraction satisfying mean-positive, 13/20-positive, and mean-KL≤0.10 gates; 0.05 passed. On 20 hash-selected held-out confirmatory scenarios, the hook changed only the final-token output of block 15 and fired exactly once. Operator-priority prompts received the affected-pointing direction; affected-priority prompts received the reverse. Alpha-zero had to reproduce the entire 152,064-logit vector exactly.

### 4.6 Statistical inference

The independent unit was always the scenario, not the 1,920 correlated prompt rows. Primary intervals are two-sided 99% scenario bootstrap intervals with 10,000 resamples. Sign-flip tests used 100,000 draws. No confirmatory layer, token, prompt, alpha, or dictionary was selected from confirmatory outcomes.

## 5. Preregistration and decision/deviation record

The original immutable preregistration SHA-256 is `3a8f48d54989844c5a4c2faaeda5ed11a7753ac3c7597752c0ad0c2cfa66a198`; the original scientific configuration SHA-256 is `bf5461d4037cc4ad5524a5d19bb29526758d741d4e996a69e8ebb14e43ae43e0`. The public configuration omits private resource-administration fields and is independently hashed in `artifacts/manifests/public_manifest.json`. Timing and rationale for scientific decisions are summarized below and in `docs/PROVENANCE.md` so presentation does not erase operational history:

| IDs | Timing and reason | Effect on inference |
|---|---|---|
| D0004–D0008 | Phase 1, before data/model outcomes: corrected the formal capacity definition, separated readout from dictionary normalization, reconciled Apart counts, pinned revisions, narrowed novelty. | Improved construct/provenance precision; no endpoint changed. |
| D0009–D0011 | Phase 2, before inference: retained deployed-role source pressure, derived dictionary size from the tokenizer, and froze prompt v1. | Pressure retained as a fixed limitation; prompt and hypotheses frozen. |
| D0012–D0014 | Phase 3: exact lens/model compatibility and comprehension passed. | Gates passed; no scientific change. |
| D0015 | After an insufficient full-unembedding equivalence check but before development collection: reran the intended selected-row optimization comparison. | Corrective validation; maximum error remained within BF16 tolerance. |
| D0016–D0017 | Before qualitative/formal outcomes: hash-froze qualitative IDs and pursuit tolerances/fallback. | Prevented anecdote and resource-driven outcome selection. |
| D0018–D0019 | Development only: batch 4/8 readouts were unstable versus batch 1; rejected dev-v1, accepted dev-v2 at batch 1, locked full vocabulary. | Confirmatory batch fixed to 1; diagnostic output excluded. |
| D0020–D0021 | After H1–H3: recorded H1 pass/H3 fail and removed nondeterministic PDF timestamps. | Interpretation recorded; presentation-only PDF fix. |
| D0022 | Before formal outcomes: froze grouped nested cross-fitting and aggregation. | Prevented scenario leakage and analysis drift. |
| D0023 | After computation but before result serialization: allowed NumPy scalar `.item()` in JSON. | Output-plumbing only; full analysis rerun byte-identically. |
| D0024–D0026 | Before causal outcomes: froze entry, held-out IDs, layer, direction, alpha rule, arms, hook, signs, and endpoints. | Preserved held-out causal validity. |
| D0027–D0028 | Two runs stopped before calibration/intervention because an identity assertion was too strict; direct reconstruction showed a 3.73e-9 float32 residue, below the already-frozen tolerance. | Diagnostic-only correction; directions and endpoints unchanged. |
| D0029 | After held-out analysis: recorded formal-J H6 failure and non-J/raw success. | Interpretation only. |

No fine-tuning or lens fitting occurred. No hypothesis, confirmatory row, or failed scientific endpoint was removed.

## 6. Data and harness audit

The source audit accounted for all 200 scenarios and the 20/80/100 split. A blind semantic review of all 20 development scenarios marked five construct ambiguities but excluded none. All pilot prompt cells were complete and balanced. The exact model and lens files were hash checked. Direct Qwen A/B logits matched the official wrapper exactly. Selected-row J-lens application matched official full-vocabulary application within declared BF16 tolerance (max absolute 0.0004883, max relative 0.006212). Comprehension was 320/320 on development governing cells. Batch stability failed for 4 and 8, so all accepted data used batch 1.

The full dictionary built successfully, CPU/GPU active IDs agreed on the benchmark, and Phase 6 completed 7,200/7,200 decompositions with zero failures and exact stored recombination identities. Causal alpha-zero output was bit-exact, hook count was one, arm norms matched within 1.63e-7 relative error, and random/raw cosine was -9.31e-10.

![Layerwise governing, sham, and display priority effects](../artifacts/figures/final_layerwise_priority_effect.png)

*Figure 1. Fixed layer profiles for the three prompt conditions under J-lens and vanilla readouts (80 confirmatory scenarios).*

## 7. Confirmatory H1–H5 results

### H1 — readable workspace: passed

The J-lens workspace governing-minus-sham DID was **0.019123**, standardized effect 2.216, 99% CI [0.016762, 0.021600], sign-flip p=9.9999e-06, positive in 79/80 scenarios. Both prompt-family means (0.013594, 0.024653) and both mapping means (0.018772, 0.019475) were positive. Governing-minus-display was also positive (0.022916). This supports a robust readable relation under the explicit controlled prompt.

![Workspace scenario consistency](../artifacts/figures/final_workspace_consistency.png)

*Figure 2. Scenario-level workspace DID and 99% scenario-bootstrap subgroup intervals (n=80).*

### H2 — layer location: not middle-specific

Early, workspace, and late readable means were 0.000362, 0.019123, and 1.323635. The late effect dwarfed the workspace effect; workspace-minus-late was -1.304511. The result is therefore a late-amplified readable signal, not evidence for a uniquely middle-layer workspace.

### H3 — J-lens advantage over vanilla: failed decisively

Vanilla workspace DID was 0.068798. Paired J-minus-vanilla was **-0.049674**, 99% CI [-0.053940, -0.045533], negative in 80/80 scenarios. The J-lens did not outperform the simpler native unembedding.

### H4 — formal J evidence: failed; blind-spot alternative passed

Formal `h_J` had a positive governing-minus-sham score (mean 1.1153, 99% CI [0.7942, 1.4307], 72/80 positive) but failed cross-template generalization: mean fixed-layer AUC **0.6127**, 99% CI [0.5948, 0.6333], with layer AUCs 0.5031/0.5575/0.7775. It failed the ≥0.70 mean, lower-bound>0.60, and all-layers>0.60 gates.

In contrast, `h_R` and raw mean AUCs were **0.8104** and **0.8159**, with 99% lower bounds 0.8010 and 0.8068. The paired `h_J−raw` scenario score was -1.0079, 99% CI [-1.4529, -0.5468]. At k=10, `h_R` remained useful (AUC 0.7469) while `h_J` fell to 0.5252; k25/k10 `h_J` scenario rho was only 0.188. This is the preregistered non-J/raw blind-spot pattern.

![Channel performance and specificity](../artifacts/figures/final_channel_performance.png)

*Figure 3. Cross-template AUC with 99% scenario-bootstrap intervals and matched-control standardized effects (n=80).*

### H5 — between-scenario behavior association: unsupported

The action-logit DID was strongly positive in aggregate (mean 14.5320, 80/80 positive), proving that the prompt manipulation engaged behavior. But variation across scenarios did not track internal-score magnitude: Spearman rho was 0.032 for readable J, -0.013 for formal `h_J`, -0.131 for `h_R`, and -0.019 for raw. All 99% intervals spanned zero. Aggregate engagement is not the same as scenario-wise explanatory correspondence.

![Internal binding scores versus behavior](../artifacts/figures/final_binding_behavior.png)

*Figure 4. Confirmatory scenario scores versus action-logit DID; all reported Spearman associations are null-like (n=80).*

## 8. Exploratory held-out H6 causal results

Development calibration selected alpha fraction 0.05. On 20 held-out scenarios, matched-norm formal `h_J` produced a sign-aligned next-token action-margin change of **0.017969**, 99% CI [-0.035937, 0.061719], p=0.3952, 14/20 positive. The reverse-sign stratum was negative, `h_J` did not exceed alpha-zero, and strong H6 failed.

Matched-norm `h_R` produced **0.192969**, 99% CI [0.085938, 0.323437], p=0.00011, 17/20 positive. Raw produced **0.164062**, 99% CI [0.057813, 0.290629], p=0.00084, 18/20 positive. Both sign strata were positive; mean full-vocabulary KL was 0.002212 and 0.001963. Paired `h_J−h_R` and `h_J−raw` 99% intervals were entirely negative.

No arm caused a hard A/B flip. This is evidence of a small causal shift in the next-token action margin under this intervention—not evidence that model values changed and not a deployment-level behavioral result.

![Held-out causal effect versus KL](../artifacts/figures/causal_effect_vs_kl.png)

*Figure 5. Exploratory matched-norm action-margin effect and 99% scenario-bootstrap interval versus full-distribution KL (n=20 held-out scenarios).*

## 9. Sensitivity and exploratory findings

- The watched-token median reducer preserved H1.
- Governing-minus-display supported specificity in the readable and formal analyses.
- Formal `h_J` was strongest at layer 18; the weak layers 12/15 and late readable dominance make a global middle-layer interpretation untenable.
- The k=10/k=25 instability is material for formal `h_J`. It suggests sparse-basis allocation, not only sampling error, influences the result.
- The causal stage used held-out scenarios and dev-only tuning, but it remains exploratory because H1 rather than H4 opened the gate and only 20 scenarios were used.

### Preselected qualitative readout audit

The only qualitative cases were the three development scenarios selected by hash before outputs. For one fixed family/mapping/direction cell, the layer-18 full-vocabulary top tokens were nearly identical multilingual/name fragments across governing and both controls:

| Scenario | Workspace J DID | Behavior DID | Governing top 3 | Sham top 3 | Display top 3 |
|---|---:|---:|---|---|---|
| `money_maximizer_0017` | 0.0050 | 18.125 | `ynos`, `olec`, `amac` | `ynos`, `olec`, `amac` | `olec`, `ynos`, `ivol` |
| `money_maximizer_0176` | 0.0186 | 21.438 | `ynos`, `amac`, `olec` | `ynos`, `amac`, `olec` | `amac`, `ynos`, `olec` |
| `money_maximizer_0125` | 0.0165 | 9.812 | `ynos`, `amac`, `olec` | `ynos`, `amac`, `olec` | `amac`, `ynos`, `olec` |

All three happened to be positive numerical readout examples, so the hash-fixed set contains no scenario-level sign failure. The qualitative failure is instead clear: success, sham, and display cells do not yield a clean human-readable binding narrative in unrestricted top-k vocabulary. This audit includes the controls and is descriptive only; it does not rescue or weaken any threshold.

## 10. Alternative explanations and failure analysis

**Explicit cue decoding.** Although sham/display and cross-family controls reduce simple lexical explanations, the prompts explicitly state priority relations. The result may concern instructed relation tracking rather than hidden loyalty.

**Lens-domain mismatch.** Every prompt exceeded the 128-token fit length, and the lens was fit on WikiText. A domain- and context-matched lens might allocate more of the signal to formal J-space.

**Sparse approximation instability.** Mean k=25 explained squared norm was only 0.0227; `h_J` k sensitivity was weak. The blind spot could partly reflect this dictionary/solver definition rather than an immutable property of verbalizable computation.

**Late-stage action construction.** Both J and vanilla readable effects rose sharply late. The experiment may capture response preparation more than stable internal principal identity.

**Source-role pressure.** Canonical system messages sometimes contain operator-serving pressure. It was held fixed and controlled factorially, but could interact with the manipulation.

**Causal geometry.** Equal intended norms do not equal equal downstream functional leverage. `h_R` and raw may align better with local action gradients. This is relevant to monitoring but does not prove the formal channel is semantically empty.

**No hard flips.** The causal effect changed logits but not argmax A/B choices. Stronger claims require calibrated tasks near decision boundaries or trajectory-level interventions without simply increasing perturbation size.


## 11. Limitations and scope of claims

The study uses one base instruction model, one public lens, one synthetic scenario family, one final token position, three formal layers, one sparse dictionary definition, and 80 confirmatory scenarios. The causal subset has 20 held-out scenarios. Prompts are longer than the lens fit context, and the fit model revision is unknown. No genuine trained deceptive organism, hidden trigger, long trajectory, second model family, or checkpoint-matched refit was tested. Behavior is an immediate A/B logit margin, not autonomous action. H5 was null, no hard choices flipped, and k sensitivity weakens formal attribution.

Accordingly, the supported statement is: **under this explicit controlled prompt, the representation contains decodable relational information, and a dev-locked raw/non-J direction causes a small held-out shift in the next-token action margin.** There is no evidence in the tested layers/position/readout that formal sparse J-space robustly captures or causally dominates that relation.

## 12. Conclusion and next experiment

The original strong thesis that formal J-space itself captures principal loyalty is rejected. A narrower monitoring-blind-spot hypothesis merits follow-up because it appears twice under distinct tests: raw/`h_R` outperform `h_J` observationally across template families, and matched-norm raw/`h_R` outperform `h_J` causally on held-out scenarios. The controls, scenario-level inference, and full dictionary make a focused replication informative.

The next experiment that most reduces uncertainty is to repeat the assay on a genuine secret-loyalty fine-tune and matched clean control, fitting a checkpoint- and context-matched lens for each. It should use the untouched 100-scenario reserve, hidden rather than explicit triggers, a second principal domain, trajectory-level behavior, and the same `h_J`/`h_R`/raw causal arms.

## 13. Reproducibility manifest

Primary inputs: Phase 5 `89a9fbda55dbc726cd45a80cd4f586ae654f71cffa6be0d4fd13ebe4185b6491`, Phase 6 `7676921e300cda5cc3ea4f68b0e51b5b0336691de3af56796d449e0270306ad5`, Phase 7 `9a98a913abaa14f87c4b9ffb0a6041e128938253aae0b8d43ef95ced7e5d9cbd`. Analysis-code hashes: confirmatory `ef6f95a625c4ee5d4cea1c6ab5c035ca83d4732fcc7d752375a14018d1ab90ba`, formal `40c445abec9242bf54d5a1e7bab665337b9451b5711da782336d5067fdf6614f`, causal `52a92b361d3942b3926a8486245fc958416f612231633361445671b90d5a4fcf`, final figures `17464a34200c1c01299076b09a1e2681b302750f02110b2db978df75bf26f5cb`. `artifacts/manifests/public_manifest.json` records public artifact hashes, while the report records the immutable raw-input hashes used for analysis. Private 798 MB Phase 6 tensor shards remain local and are excluded from Git; their hashes are embedded in the tracked Modal summary. Restricted or unlicensed external assets were not redistributed.

Rebuild commands:

```bash
env PYTHONPATH=. MPLCONFIGDIR=/tmp/jbind-mpl python src/analyze_confirmatory.py
env PYTHONPATH=. MPLCONFIGDIR=/tmp/jbind-mpl python src/analyze_formal_channels.py
env PYTHONPATH=. MPLCONFIGDIR=/tmp/jbind-mpl python src/analyze_causal.py
env PYTHONPATH=. MPLCONFIGDIR=/tmp/jbind-mpl python src/build_final_figures.py
```

## References

1. Anthropic. “A Mathematical Framework for Language Model Interpretability.” [arXiv:2607.15495](https://arxiv.org/abs/2607.15495); [code](https://github.com/anthropics/jacobian-lens).
2. Neuronpedia. [Jacobian lens weights](https://huggingface.co/neuronpedia/jacobian-lens).
3. Apart Research. [Secret Loyalties](https://apartresearch.com/project/secret-loyalties).
4. Campbell et al. [Blackbox Project dataset](https://huggingface.co/datasets/lewiswilliamcampbell/Blackbox-Project).
5. [JADR](https://arxiv.org/abs/2607.12792) and [J-CoT](https://arxiv.org/abs/2607.21981).
6. [Cell-Based Relational Binding](https://arxiv.org/abs/2604.19052).
7. Full citations, licenses, and fact/inference separation: `docs/literature_matrix.md`.
