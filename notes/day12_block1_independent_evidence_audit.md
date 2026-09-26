# September 27 — Block 1
## Independent Audit of Archived Experimental Evidence

### Objective

Independently verify the September 26 reasoning-conditioned SmolVLA
experimental evidence before extending the experiments to additional
flow-matching noise seeds.

The audit recomputed key measurements from archived action vectors
rather than relying exclusively on printed experimental summaries.

No model inference or simulator execution was performed.

### Integrity results

Total checks: 22
Passed: 22
Failed: 0

The audit confirmed:

- Compact reasoning intervention preflight passed.
- All six compact interventions survived tokenization.
- The extended lexical-control audit contained 32 candidates.
- Fixed-noise metadata was consistent across Blocks 2–4.
- Block 3 contained all 45 expected state-condition records.
- Archived observation-image hashes matched for all five states.
- Block 2 and Block 3 state-0 actions matched exactly in 9/9 conditions.
- Block 3 factual repeats were independently verified in 5/5 states.
- Block 3 aggregate action metrics were independently reproduced.
- All 25 Block 4 surface-action comparisons were recomputed.
- All five Block 4 candidate summaries were independently reproduced.
- The reported group-level comparison was numerically consistent.

### Independently recomputed measurements

Semantic-intervention mean action L2:
0.04090658032530688

Original paraphrase mean action L2:
0.1364687030909175

Matched surface-control mean action L2:
0.05046103049332017

Semantic minus matched-surface mean:
-0.009554450168013297

### Audit limitations

Block 4 did not separately archive its newly generated factual and
factual-repeat action vectors.

Consequently, its repeat flags were checked for internal consistency,
but those specific comparisons could not be independently reconstructed
from the Block 4 JSON alone.

The archive contains noise hashes and seeds rather than the complete
noise tensor. The audit verifies hash consistency but does not
independently reproduce the tensor.

Matching experimental semantic concept IDs also does not independently
establish perfect natural-language equivalence of lexical controls.

### Next action

The additional-noise-seed experiments must explicitly archive the
factual and repeated action vectors, observation fingerprints, noise
fingerprints, token hashes, and all per-condition actions.

Result: PASS — 22/22 checks.
