# UESTC MSc Midterm — Evidence and Form-Readiness Audit

**Scheduled research day:** October 1, 2026.

**Catch-up audit prepared:** October 2, 2026.

**Research checkpoint:** `60d5c3e`.

**Status:** Research-document preparation only.
No claim is made that the university's official midterm evaluation
or submission has been completed.

## 1. Source and form identification

Original user-provided Word form:
`reports/midterm/Midterm_Report_Draft.docx`

The extracted title identifies it as the UESTC Thesis Mid-term
Evaluation Form for International Graduate Students.

It includes university administrative, research-progress,
research-findings, problem-solving, and evaluator sections.

The original document remains unchanged. The audit does not
automatically establish whether every form field has been
completed, particularly where table cells or checkboxes
require visual confirmation.

## 2. Independently supported thesis progress

The research concerns improving causal reasoning–action
faithfulness in Vision–Language–Action models for robotic
manipulation.

Completed research engineering includes a pretrained SmolVLA
inference/evaluation pathway and historical short-horizon
LIBERO simulator feasibility experiments.

An integrated preliminary Paper 1 manuscript was prepared
and independently reviewed by September 30.

The historical prompt-based diagnostic comprises five archived
initial states, three sampling-noise seeds, fifteen paired
state/seed groups, and 165 first-action comparison records.

The combined semantic-intervention mean first-action L2 is
0.0459959472.

The same-length lexical-control mean is
0.0418104334.

Their descriptive ordering varies across the recorded noise
seeds.

The expected-state contrast is
-0.0126433839 using three controls
and +0.0053330208 after
excluding the potentially meaning-changing phrase
'ready gripping'.

These are descriptive repeated measurements, not 165
independent robotic trials or evidence of improved
causal reasoning–action faithfulness.

## 3. Separately verified adapter development

A separately supplied five-field conditioning-adapter interface
has been integrated into the actual pretrained checkpoint.

The zero adapter preserves the tested original first-action
prediction.

The deterministic fixed nonzero probe is untrained and uses
synthetic categorical IDs without independent semantic
validation.

The normalized first-action L2 values are:

- Adapter activation: 0.534454846213.
- Single categorical-ID change: 0.542338997084.

The corresponding postprocessed values are:

- Adapter activation: 0.146366214769.
- Single categorical-ID change: 0.161583914040.

The September 29 real-checkpoint investigation recorded
eleven first-action inferences and no adapter training or
simulator actions within those experiments.

Earlier short-horizon simulator actions are separate feasibility
evidence and are not a full benchmark success-rate result.

## 4. Major unresolved scientific problems

- Establish independently reviewed meanings for the structured
  reasoning fields and categorical identifiers.
- Specify the supervised adapter-training objective and the
  exact frozen-backbone/parameter-update contract.
- Define leakage-safe training, validation, and testing splits.
- Develop semantically reviewed controls and coherent,
  instruction-consistent interventions.
- Validate physical action direction and gripper-command
  semantics rather than interpreting action L2 alone.
- Conduct held-out evaluation and separate closed-loop
  multi-task robot testing.

No trained-adapter performance improvement, independent
semantic correctness, held-out generalization, or benchmark
task-success improvement has been demonstrated.

## 5. Official midterm-form information requiring confirmation

The research evidence alone does not establish the official
thesis-proposal approval date, earned-credit compliance,
student-identification fields, or the form's required
institutional approvals.

Publication or research-output entries must be verified
individually against the form's authorship and status rules.
A preliminary manuscript is not automatically a published,
accepted, or submitted research output.

Evaluation-group opinions, voting decisions, signatures,
and school approval belong to authorized evaluators and
must not be fabricated or pre-completed.

## 6. Preparation status and next steps

**Ready for source-grounded drafting:** Research progress,
preliminary findings, scientific problems, limitations, and
proposed next experiments.

**Requires separate confirmation:** Administrative fields,
proposal approval and credit status, qualifying research
outputs, and any official review/submission status.

**Next action:** Independently verify this audit, then prepare
the form-aligned research narrative while preserving the
original Word document and review sections.

The October 1 catch-up preparation is being performed on
October 2 and is not backdated to imply earlier execution.

## 7. Evidence provenance

Integrated preliminary manuscript:
`papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`

Supervisor-facing historical evidence snapshot:
`reports/midterm/2026-10-01_evidence_snapshot.md`

Machine-readable numerical results:
`outputs/day15/07_results_recomputed_metrics.json`

September 30 cross-section review:
`outputs/day15/11_integrated_manuscript_review.txt`

This audit's machine-readable evidence record:
`outputs/day16/01_midterm_evidence_audit.json`
