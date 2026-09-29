# Paper 1 — September 30 Manuscript Blueprint

Status: Preliminary writing architecture, not a submitted manuscript.

## Working title

Controlled Evaluation of Reasoning–Action Faithfulness in
Stochastic Vision–Language–Action Models for Robotic Manipulation

The final manuscript title remains subject to research scope
and supervisor review.

## Proposed manuscript structure

1. Abstract — problem, experimental controls, descriptive findings,
   scope, and limitations; draft after the main sections.

2. Introduction — why observed action differences alone cannot
   establish reasoning–action faithfulness in stochastic VLA systems.

3. Related Work — VLA inference, action stochasticity, structured
   reasoning, interventions, and evaluation. Literature claims and
   citations still require individual source verification.

4. Methodology — distinguish the historical text-compiled interface
   `pi_pretrained(I, C(L,r), epsilon)` from the separately supplied
   adapter interface `h_state + Delta_phi(r)`.

5. Experimental Protocol — archived states, fixed noise, intervention
   registry, semantic versus lexical controls, tokenizer checks,
   preprocessing, and independently recorded evidence.

6. Preliminary Results A — September 26–27 prompt-based diagnostic
   results. Three seeds, five states, 15 state/seed groups, and
   165 comparison rows in the historical draft.

7. Preliminary Results B — September 28–29 adapter engineering:
   synthetic validation, real-checkpoint original-instruction baseline,
   zero-initialized adapter identity, and fixed untrained probe
   sensitivity.

8. Discussion — stochasticity, lexical-control validity, experimental
   confounding, repeatability, scope of isolated input interventions,
   and requirements for semantic action evaluation.

9. Limitations and Next Experiments — no supervised adapter training,
   no validated semantics for synthetic IDs, no generalization result,
   and no September 29 closed-loop success evaluation.

10. Conclusion — limited to supported measurement and engineering
    findings; do not assert improved causal reasoning–action faithfulness.

11. Evidence and Reproducibility — source manifests, experiment scripts,
    saved input fingerprints, verification records, and Git history.

## Research-stage separation

| Stage | Interface | Evidence status |
|---|---|---|
| Historical prompt diagnostics | `pi(I, C(L,r), epsilon)` | Measured prompt sensitivity, not a learned reasoning pathway |
| Synthetic adapter prototype | `h_state + Delta_phi(r)` | Engineering validation on synthetic inputs |
| Real-checkpoint zero adapter | Original text + separate zero delta | Exact first-action baseline preservation |
| Real-checkpoint fixed nonzero probe | Original text + synthetic categorical IDs | Controlled technical action sensitivity |
| Trained reasoning-conditioned policy | Proposed learned interface | Not yet implemented and evaluated as a trained method |

The September 28 addendum's earlier outstanding-integration status
must be read in its original date context. The September 29 addendum
documents the subsequent real-checkpoint experiments.

## Historical diagnostic values

The existing September 27 preliminary manuscript reports
a combined semantic-intervention first-action L2 mean of
0.0459959472, same-length surface-control mean of 0.0418104334,
and original paraphrase mean of 0.1201834280.

These belong to the text-compiled prompt diagnostic track.
They must not be pooled with the original-instruction adapter results.

## Independently recomputed real-checkpoint probe values

| Comparison | Normalized first-action L2 | Postprocessed first-action L2 |
|---|---:|---:|
| Adapter activation | 0.534454846213 | 0.146366214769 |
| One categorical ID change | 0.542338997084 | 0.161583914040 |

Eleven first-action pretrained-checkpoint inferences are recorded
across September 29's three blocks, with zero training steps
and zero simulator actions during those experiments.

## Protocol issue requiring explicit resolution

The five-field representation is `r=(q,e,rho,u,g)`. The historical
gripper-intention condition is a diagnostic intervention.
Its precise mapping to the representation and annotations must
be specified from the implemented protocol, without silently
introducing a sixth independently learned field.

## Claim boundaries

Supported: controlled first-action diagnostics, technical
adapter integration, zero-output baseline preservation,
and fixed untrained categorical-input sensitivity.

Not supported: demonstrated learning of causal reasoning,
independently validated semantics of synthetic IDs,
improved robotic task success, or broader generalization.

Earlier 25 short-horizon simulator actions are separate
infrastructure feasibility evidence, not a full benchmark.

## Evidence-map location

`outputs/day15/01_manuscript_evidence_map.json`

Historical original files are retained unchanged.
