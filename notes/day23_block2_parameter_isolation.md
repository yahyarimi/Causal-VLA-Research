# Day 23 — Block 2: Parameter Isolation

Starting commit: `19196fb`.

The real local SmolVLA checkpoint contains 604,934,176 parameters, all explicitly frozen for the auxiliary-only preflight.

The reasoning head contains 47,089 parameters. Of these, 44,206 are approved for auxiliary-gradient diagnostics, while 2,883 unsupported gripper-subhead parameters remain frozen.

The historical adapter contains 1,000,672 parameters and remains frozen in auxiliary-only mode. Its categorical encoding is not approved for current annotation training.

The parameter allowlist, optimizer membership, seven surrogate negative tests and three real-checkpoint negative tests passed.

No optimizer step or learned training occurred. Real native-action-loss gradient ownership, complete weight integrity checks and further G5 evidence remain pending.

**G5: UNVERIFIED. Training readiness: FALSE.**
