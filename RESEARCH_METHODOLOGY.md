# Research methodology

Use observations to propose hypotheses, record a prospective design, and evaluate that design on held-out examples. Numerical co-activation, similarity, attribution gradients, and gate scores can help locate candidates. A narrative proposed by a model is hypothesis text. The evidence record captures an actual measurement and its limits.

`atlas_find_evidence` groups paired ablations by checkpoint fingerprint, intervention and control coordinates, layer and site, target and reference tokens, direction, effect threshold, and control tolerance. The separate evaluation ID hashes the held-out token set. Matching evaluation IDs reveal reuse even when a dataset label or prompt order changes. Different IDs can still overlap.

Mixed local verdicts flag a scope with both supporting and contradictory local measurements. Investigate matching prompts, runtime settings, and sampling before treating them as independent replications. Imported measurements have separate counts, and the tool does not pool effects.

`atlas_compare_evaluations` reports shared held-out sequences, their intersection divided by the union, and discovery-to-held-out reuse in each direction. It compares exact token sequences on one checkpoint. Paraphrases and data with a shared origin may still be dependent.

## Known mechanism example

The analytic fixture embeds token value `t` in coordinate 0. Its single causal attention head gives equal probability to positions visible at each token. The value projection preserves coordinate 0, and the readout maps that coordinate into token 1's logit at twice its magnitude. For a two-token sequence `[t, 0]`, the attention contribution to the last-token logit margin (token 1 versus token 0) is exactly `t`.

```sh
uv run --no-sync python examples/recover_mechanism.py --approve-fixture
```

The example finds attribution at attention coordinate 0 on discovery input `[2, 0]`. It tests `[4, 0]`, `[6, 0]`, `[8, 0]`, and `[10, 0]` as held-out inputs. A baseline, coordinate-0 ablation, and coordinate-1 negative control are evaluated independently for every example. The held-out mean effect is 7 logit units. The coordinate-1 control effect is zero. Regression tests also evaluate the opposite prespecified direction and guard against conclusions when the negative control moves.

## Interpretation rules

A plan declares a dataset label and disjoint discovery and held-out token sequences. The software checks equality of token sequences. The researcher controls sampling, leakage between paraphrases or source data, and label accuracy. Include prompt construction, tokenizer, provenance, sample unit, hypotheses, and prespecified thresholds in a reproducibility record. Use a stronger control and a larger, representative evaluation when the mechanism warrants it.

This experiment scores a paired last-position token logit difference. For each of baseline and zero ablation on the target and control coordinates, it records the raw margin on every held-out sequence. Positive oriented effects match the prespecified direction. NeuralAtlas computes two percentile bootstrap intervals at 97.5% using 4,096 resamples. A supporting result requires the target interval to clear the minimum effect and the control interval to stay within the equivalence tolerance. An opposite-direction interval clearing the threshold can contradict the claim when the control passes. The resulting bounds are descriptive on small or dependent datasets. Repeated hypothesis search, correlated prompts, and repeated comparisons require study-specific corrections.

The verified statement is generated from the design, independent of the proposed natural-language explanation. An interpretation can use verified status only for that statement, its exact affected coordinate, and matching local experiment evidence. Confidence is a researcher-provided judgement on a zero-to-one scale. The effect size, uncertainty, control outcome, and validation status are stored separately. Imported measurements retain their score data and carry untrusted status until locally reproduced.

The intervention zeroes one last-token output coordinate for one forward pass. It can establish a context-specific functional effect. Evidence about an entire circuit, a semantic feature, a particular expert, or a mechanism across architectures requires further design and corroboration.

### Reproducibility

Store the model fingerprint, execution profile, library versions, input sequences, hypothesis, site, both token IDs, control, intervention, thresholds, seeds, and outcome. The worker enables PyTorch deterministic algorithms and reports device and dtype. Device, kernels, and library changes can affect numerical results. Compare quantizations as different fingerprints and repeat the same design with consistent tokenization and execution conditions. Record any static differences in storage type or architecture metadata.
