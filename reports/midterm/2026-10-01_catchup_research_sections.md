# UESTC Midterm — Research Sections (Working Draft)

**Thesis:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation

**Scheduled research day:** October 1, 2026

**Draft prepared during catch-up:** October 2, 2026

**Research evidence checkpoint:** `73ccffa`

**Document status:** Student research draft for review.
Not an approved, signed, or submitted university form.

The following sections follow the original UESTC
international graduate student midterm evaluation form.
The numbered form locations are included for editing
guidance and are not intended to appear as university
evaluation decisions.

## Section 3 — Research Progress of Thesis

The central objective of this research is to investigate
whether the reasoning information associated with a
Vision–Language–Action (VLA) model is reflected faithfully
in its robotic actions. The work focuses on robotic
manipulation and examines the relationships among visual
observations, language instructions, structured reasoning,
and predicted robot actions.

The first stage established the research environment
for evaluating a pretrained SmolVLA policy and using
LIBERO-based robotic manipulation experiments. This
included investigation of the model's inference pathway,
first-action outputs, and short-horizon simulator
feasibility. The earlier simulator tests were engineering
checks; they did not establish benchmark task success.

The second stage developed a controlled diagnostic
protocol that compared changes to reasoning-related
prompt content against matched lexical controls.
The historical experiment used five archived initial
states and three sampling-noise seeds. This produced
165 first-action comparison records organized into
15 paired state/seed groups, rather than 165 independent
robotic trials.

Across the recorded comparisons, the mean first-action
L2 difference for the semantic intervention conditions
was 0.0459959472, compared with 0.0418104334
for the matched-length lexical controls. The ordering
was not stable across all sampling-noise seeds.

Further sensitivity analysis demonstrated that the
choice of lexical control materially affected the
interpretation. The expected-state translation contrast
was -0.0126433839 against three controls, but became
+0.0053330208 after excluding the potentially
meaning-changing phrase 'ready gripping'.

The third stage implemented a separate structured
conditioning pathway for the pretrained VLA model,
using five input fields and an additive adapter interface.
Testing verified baseline preservation with a zero
adapter and controlled first-action sensitivity to a
fixed, nonzero, untrained probe.

In the archived real-checkpoint investigation, eleven
first-action inferences were recorded. The normalized
first-action L2 difference under fixed-probe activation
was 0.534454846213,
and the difference produced by changing one synthetic
categorical input was
0.542338997084.
The inputs' intended semantic meanings have not been
independently validated.

Finally, the methodology and preliminary results were
consolidated into an integrated Paper 1 working
manuscript and independently reviewed for source
integrity, numerical consistency, and limitations.

These results provide an experimental foundation for
studying reasoning-conditioned robotic action generation.
They do not yet demonstrate improved learned causal
faithfulness, held-out generalization, or closed-loop
task-success performance.

## Section 4 — Research Findings at Certain Stages

**Administrative drafting status: PENDING VERIFICATION.**

The university form restricts this section to qualifying
research outputs, including eligible journal papers,
conference papers, patents, and research awards. It
specifies authorship restrictions and requires the
appropriate status to be identified for work that is
accepted, submitted, or intended for submission.

The currently verified project evidence establishes
a preliminary Paper 1 manuscript, experimental
records, and methodological development. It does not,
by itself, establish an eligible publication,
submission, acceptance, patent, or research award.

**Do not paste an unverified publication claim into
the official form.** Before completing this field,
confirm each qualifying output's bibliographic
details, authorship order, relationship to the thesis,
and documented publication or submission status.

The experimental findings described in Section 3
remain research progress and should not be
misrepresented as formally published results.

## Major Problems and Solutions — Item 1:
## Uncompleted Research Work and Technical Challenges

The main scientific objective remains incomplete:
the research has not yet demonstrated that learning
from meaningful structured reasoning information
improves the relationship between reasoning and
robotic action.

A principal methodological challenge is establishing
the semantics of the structured reasoning fields.
The fixed probe currently uses synthetic categorical
identifiers, and the recorded action differences
do not establish that these identifiers represent
correct or causally grounded reasoning.

A second challenge concerns experimental controls.
Some lexical changes can alter the intended meaning
of a manipulation instruction. The observed reversal
in the expected-state comparison shows the importance
of reviewing intervention and control semantics.

A third challenge is evaluation beyond action-vector
sensitivity. Differences measured at the first
predicted action do not establish that changes are
physically appropriate, that gripper actions have the
intended effect, or that complete manipulation tasks
are performed successfully.

Finally, a trained adapter, reliable reasoning
annotations, controlled held-out evaluation, and
multi-task closed-loop validation remain outstanding.

The available evidence does not independently establish
whether these remaining tasks represent departures
from an approved proposal timeline; that comparison
requires the approved proposal and its schedule.

## Major Problems and Solutions — Item 2:
## Proposed Solutions and Subsequent Research Plan

The next stage will first define and review the
meaning of each structured reasoning field. Reasoning
annotations will be developed with explicit links to
the visual observation, task instruction, intended
intermediate state, and robot action. Ambiguous
annotations and potentially meaning-changing lexical
controls will be identified and reviewed before use.

A reproducible adapter-training protocol will then be
specified. It will document the pretrained backbone,
which model parameters remain frozen, which adapter
parameters are trained, the training objective,
the input/output interfaces, and checkpoint
restoration requirements.

Training and evaluation data will be separated using
a leakage-safe protocol. The comparison will include
the original pretrained policy, the zero-adapter
control, an appropriately trained conditioning
adapter, and negative controls such as shuffled
reasoning identifiers where methodologically valid.

Evaluation will distinguish first-action sensitivity
from genuine reasoning–action faithfulness.
Measurements should examine whether action changes
are consistent with the intended task semantics,
rather than treating a larger action difference
as inherently more faithful.

After offline validation, eligible models will be
evaluated separately in multi-task closed-loop
robotic manipulation trials, reporting task-success
outcomes and relevant failure cases. These are
planned experiments; they have not been completed
as part of this midterm preparation.

Research claims, datasets, controls, metrics, and
experimental configurations will continue to be
recorded in reproducible manifests and verified
against the actual experiment outputs.

## Official Fields Reserved for Confirmation

The following information must not be inferred from
the experiment files: official proposal-approval
date, academic-credit compliance, student
identification details, or administrative approval.

Supervisor comments, evaluation dates and locations,
expert-group membership, voting results, conclusions,
signatures, and school approval remain reserved for
the authorized university reviewers.

No review, university approval, publication, or
official form submission is asserted by this draft.

## Source References (Keep for Research Review)

- `reports/midterm/2026-10-01_catchup_evidence_audit.md`
- `outputs/day16/01_midterm_evidence_audit.json`
- `outputs/day16/02_midterm_evidence_verification.txt`
- `papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`
- `outputs/day15/07_results_recomputed_metrics.json`

**Research activity in this drafting block:**
No additional pretrained inference, adapter training,
or simulator actions.
