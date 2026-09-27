# September 28 — Block 4
## Daily Research Consolidation and Next Implementation Gate

### Research objective

Strengthen Paper 1's experimental-control protocol and begin
implementing a separately trainable reasoning-conditioning mechanism.

### Block 1 — Evidence integrity

Recovered the failed final manuscript quality-gate result from
September 27, corrected its brittle wording assertion, and reran
both manuscript validators successfully.

The original failure remains preserved in Git history.

No archived inference results were changed.

Commit: d505966.

### Block 2 — Revised intervention protocol

Registered 13 historical conditions using canonical reasoning
definitions and archived tokenizer evidence.

Five conditions represent atomic semantic interventions.
Four localized lexical candidates remain provisional.
"Ready gripping" remains an ambiguous lexical probe.

Seven deliberately invalid test cases were rejected.

No lexical condition has independently verified semantic
equivalence. No new coherent intervention has been scene-validated.

Commit: 32dbf02.

### Block 3 — First trainable adapter prototype

Implemented a separate five-field categorical reasoning encoder:

    z_r = f_phi(r_t)

The prototype modifies a projected state embedding:

    h_s_conditioned = state_proj(s_t) + z_r

The final adapter projection is initially zero, preserving
the baseline output before adapter training.

Two synthetic CPU tests demonstrated baseline preservation,
finite nonzero gradients, later gradient flow into field
embeddings, conditional downstream output changes, unchanged
frozen stand-in parameters, and reliable hook cleanup.

These are synthetic engineering tests. The actual SmolVLA
checkpoint was not loaded or trained in Block 3.

Commit: 86c0bba.

### Scope of today's research contribution

A versioned experimental-control protocol and the first
separately trainable reasoning-adapter prototype have been
implemented and tested.

Neither the protocol registry nor synthetic adapter training
establishes causal reasoning-action faithfulness in robotics.

### September 29 — Full-checkpoint integration objective

Use the actual pinned SmolVLA checkpoint and original task
instruction, keeping reasoning IDs separate from task text.

First perform a read-only baseline inference with one archived
observation and a preserved explicit noise tensor.

Then attach the zero-initialized adapter temporarily to
policy.model.state_proj and verify:

1. Exact equality with the unmodified model prediction.
2. Exactly one hook invocation per prefix construction.
3. Identical observation, instruction, and noise inputs.
4. Correct adapter hidden dimension and tensor device/dtype.
5. Hook cleanup and restoration of the original model output.
6. No modification of the pretrained checkpoint.

For a separately labeled technical sensitivity test, only
after baseline equivalence, use an explicitly nonzero adapter
to verify that the real prediction pathway can respond to
reasoning IDs. This is not a learned faithfulness evaluation.

Avoid contaminated action queues and stale prefix caches.
Use a new or reset policy state for independently compared
conditions.

Before genuine adapter training, establish a supervised
dataset, categorical vocabulary, frozen-parameter contract,
training target, held-out split, and resource budget.

The full checkpoint test should run on CPU first. GPU training
is not authorized solely by the successful synthetic tests.

### Paper and midterm reporting

Include the adapter as preliminary implementation progress.

Do not include its synthetic training loss as a robotics
evaluation metric or report full-checkpoint integration as
already completed.
