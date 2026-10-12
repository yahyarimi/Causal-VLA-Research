from pathlib import Path
import json
import subprocess

CANDIDATES = Path(
    "outputs/day20/03_real_candidate_annotations.json"
)

SELECTION = Path(
    "outputs/day20/01_real_annotation_selection.json"
)

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

EXPECTED_HEAD = "f74cd70"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

def walk(obj):
    """Yield every nested object."""
    yield obj

    if isinstance(obj, dict):
        for v in obj.values():
            yield from walk(v)

    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)

def find_reasoning_dict(obj):
    """
    Locate exactly one nested dict whose keys are q,e,rho,u,g.
    """
    matches = []

    for x in walk(obj):
        if (
            isinstance(x, dict)
            and set(x.keys()) == set(FIELDS)
            and len(x) == 5
        ):
            matches.append(x)

    req(
        len(matches) == 1,
        f"expected one five-field reasoning object, found {len(matches)}"
    )

    return matches[0]

def find_candidate_list(obj):
    """
    Recover a 10-item candidate list robustly without assuming
    a particular top-level key name.
    """
    matches = []

    for x in walk(obj):
        if (
            isinstance(x, list)
            and len(x) == 10
            and all(isinstance(y, dict) for y in x)
            and all("packet_id" in y for y in x)
        ):
            try:
                for y in x:
                    find_reasoning_dict(y)
                matches.append(x)
            except RuntimeError:
                pass

    req(
        len(matches) == 1,
        f"expected one 10-item candidate list, found {len(matches)}"
    )

    return matches[0]

def find_selected_list(obj):
    matches = []

    for x in walk(obj):
        if (
            isinstance(x, list)
            and len(x) == 10
            and all(isinstance(y, dict) for y in x)
            and all("packet_id" in y for y in x)
        ):
            matches.append(x)

    req(
        len(matches) >= 1,
        "could not locate selected transition list"
    )

    # Block 1 has one authoritative 10-transition list.
    return matches[0]

print("=" * 72)
print("DAY 20 BLOCK 2 — INDEPENDENT CANDIDATE ANNOTATION VERIFICATION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

candidate_doc = json.loads(CANDIDATES.read_text())
selection_doc = json.loads(SELECTION.read_text())
protocol = json.loads(PROTOCOL.read_text())

# ---------------------------------------------------------
# 2. Recover candidate and selected sets
# ---------------------------------------------------------

candidates = candidate_doc["candidates"]

req(
    isinstance(candidates, list),
    "candidate_doc['candidates'] must be a list"
)

req(
    len(candidates) == 10,
    f"expected 10 candidate annotations, found {len(candidates)}"
)
selected = find_selected_list(selection_doc)

candidate_ids = [
    x["packet_id"]
    for x in candidates
]

selected_ids = [
    x["packet_id"]
    for x in selected
]

req(
    len(set(candidate_ids)) == 10,
    "candidate packet IDs are not unique"
)

req(
    set(candidate_ids) == set(selected_ids),
    "candidate set does not exactly match Block 1 selection"
)

print("PASS: exactly 10 candidate annotations recovered")
print("PASS: candidate IDs exactly match Block 1 selection")

# ---------------------------------------------------------
# 3. Protocol vocabularies
# ---------------------------------------------------------

req(
    protocol["global_rules"]["reasoning_fields"] == FIELDS,
    "protocol schema changed"
)

q_vocab = set(
    protocol["fields"]["q"]["canonical_values"]
)

rho_vocab = set(
    protocol["fields"]["rho"]["canonical_relations"]
)

u_arm_vocab = set(
    protocol["fields"]["u"]["canonical_arm_intentions"]
)

u_gripper_vocab = set(
    protocol["fields"]["u"]["canonical_gripper_intentions"]
)

g_vocab = set(
    protocol["fields"]["g"]["canonical_values"]
)

# ---------------------------------------------------------
# 4. Verify every candidate
# ---------------------------------------------------------

uncertain_counts = {
    "q": 0,
    "e": 0,
    "rho": 0,
    "u_arm": 0,
    "u_gripper": 0,
    "g": 0,
}

for candidate in candidates:
    packet_id = candidate["packet_id"]
    reasoning = candidate["reasoning"]

    req(
        isinstance(reasoning, dict),
        f"{packet_id}: reasoning must be a dictionary"
    )

    req(
        set(reasoning.keys()) == set(FIELDS)
        and len(reasoning) == 5,
        f"{packet_id}: reasoning schema changed"
    )

    req(
        set(reasoning.keys()) == set(FIELDS),
        f"{packet_id}: reasoning schema changed"
    )

    # q
    q = reasoning["q"]

    req(
        isinstance(q, str) and q in q_vocab,
        f"{packet_id}: q outside protocol vocabulary: {q!r}"
    )

    if q == "uncertain":
        uncertain_counts["q"] += 1

    # e
    e = reasoning["e"]

    req(
        isinstance(e, str) and len(e.strip()) > 0,
        f"{packet_id}: invalid e"
    )

    if e == "uncertain":
        uncertain_counts["e"] += 1

    # rho
    rho = reasoning["rho"]

    req(
        isinstance(rho, dict),
        f"{packet_id}: rho must remain a structured single field"
    )

    req(
        set(rho.keys())
        == {"subject", "relation", "reference"},
        f"{packet_id}: rho structure changed"
    )

    req(
        rho["relation"] in rho_vocab,
        f"{packet_id}: rho relation outside protocol vocabulary"
    )

    req(
        isinstance(rho["subject"], str)
        and len(rho["subject"].strip()) > 0,
        f"{packet_id}: invalid rho subject"
    )

    req(
        isinstance(rho["reference"], str)
        and len(rho["reference"].strip()) > 0,
        f"{packet_id}: invalid rho reference"
    )

    if rho["relation"] == "uncertain":
        uncertain_counts["rho"] += 1

    # u
    u = reasoning["u"]

    req(
        isinstance(u, dict),
        f"{packet_id}: u must remain structured"
    )

    req(
        set(u.keys())
        == {"arm_intention", "gripper_intention"},
        f"{packet_id}: u structure changed"
    )

    req(
        u["arm_intention"] in u_arm_vocab,
        f"{packet_id}: arm intention outside protocol vocabulary"
    )

    req(
        u["gripper_intention"] in u_gripper_vocab,
        f"{packet_id}: gripper intention outside protocol vocabulary"
    )

    if u["arm_intention"] == "uncertain":
        uncertain_counts["u_arm"] += 1

    if u["gripper_intention"] == "uncertain":
        uncertain_counts["u_gripper"] += 1

    # g
    g = reasoning["g"]

    req(
        isinstance(g, str) and g in g_vocab,
        f"{packet_id}: g outside protocol vocabulary: {g!r}"
    )

    if g == "uncertain":
        uncertain_counts["g"] += 1

    # -----------------------------------------------------
    # Ground-truth promotion must not exist in Block 2.
    # -----------------------------------------------------

    for x in walk(candidate):
        if not isinstance(x, dict):
            continue

        if "accepted_ground_truth" in x:
            req(
                x["accepted_ground_truth"] is False,
                f"{packet_id}: prematurely accepted as ground truth"
            )

        if "annotation_status" in x:
            status = str(
                x["annotation_status"]
            ).lower()

            req(
                status not in {
                    "accepted",
                    "ground_truth",
                    "accepted_ground_truth",
                },
                f"{packet_id}: prematurely accepted"
            )

# Every gripper intention must remain uncertain because
# sign semantics are still unresolved.
req(
    uncertain_counts["u_gripper"] == 10,
    "all ten gripper intentions must remain uncertain"
)

print("PASS: 10/10 reasoning schemas are exactly (q,e,rho,u,g)")
print("PASS: q values conform to verified protocol vocabulary")
print("PASS: e values are normalized non-empty semantic entities/uncertain")
print("PASS: rho remains one structured reasoning field")
print("PASS: rho relations conform to protocol vocabulary")
print("PASS: u contains arm_intention + gripper_intention only")
print("PASS: u arm values conform to protocol vocabulary")
print("PASS: g values conform to protocol vocabulary")
print("PASS: all 10 gripper intentions remain uncertain")
print("PASS: no sixth reasoning field exists")

# ---------------------------------------------------------
# 5. Candidate-document scientific status
# ---------------------------------------------------------

# Search nested count/status objects without assuming the
# exact top-level layout.
accepted_count_values = []
candidate_count_values = []
g1_values = []
g2_values = []
training_values = []

for x in walk(candidate_doc):
    if not isinstance(x, dict):
        continue

    for key, value in x.items():
        k = key.lower()

        if k in {
            "accepted_real_annotations",
            "accepted_real_reasoning_annotations",
            "accepted_reasoning_annotations",
            "accepted_annotations",
            "accepted_ground_truth_annotation_count",
        }:
            accepted_count_values.append(value)

        if k in {
            "candidate_real_annotations",
            "candidate_real_reasoning_annotations",
            "candidate_reasoning_annotations",
            "candidate_annotations",
            "candidate_annotation_count",
        }:
            candidate_count_values.append(value)

        if k == "g1_field_semantics":
            g1_values.append(value)

        if k == "g2_ground_truth_annotations":
            g2_values.append(value)

        if k == "training_ready":
            training_values.append(value)

req(
    accepted_count_values,
    "accepted-annotation count not recorded"
)

req(
    all(x == 0 for x in accepted_count_values),
    "accepted annotation count must remain zero"
)

req(
    candidate_count_values,
    "candidate-annotation count not recorded"
)

req(
    any(x == 10 for x in candidate_count_values),
    "candidate annotation count does not record 10"
)

req(
    g1_values and all(
        str(x).lower() == "verified"
        for x in g1_values
    ),
    "G1 must remain VERIFIED"
)

req(
    g2_values and all(
        str(x).lower().startswith("unverified")
        for x in g2_values
    ),
    "G2 must remain UNVERIFIED in Block 2"
)

req(
    training_values
    and all(x is False for x in training_values),
    "training readiness must remain FALSE"
)

print("PASS: candidate annotation count = 10")
print("PASS: accepted ground-truth annotation count = 0")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains UNVERIFIED pending Block 3 review")
print("PASS: training readiness remains FALSE")

# ---------------------------------------------------------
# 6. Evidence-boundary safeguard
# ---------------------------------------------------------

source_text = Path(
    "experiments/day20/03_create_candidate_annotations.py"
).read_text().lower()

req(
    "temporal fraction" in source_text
    or "temporal_fraction" in source_text,
    "temporal sampling safeguard not documented"
)

req(
    "gripper" in source_text
    and "uncertain" in source_text,
    "gripper uncertainty safeguard not documented"
)

req(
    "accepted" in source_text,
    "candidate/accepted boundary not documented"
)

print("PASS: temporal coverage safeguard documented")
print("PASS: gripper uncertainty safeguard documented")
print("PASS: candidate-vs-accepted boundary documented")

print()
print("UNCERTAINTY COUNTS")
print(
    "q={q} e={e} rho={rho} u_arm={u_arm} "
    "u_gripper={u_gripper} g={g}".format(
        **uncertain_counts
    )
)

print()
print("DAY 20 BLOCK 2 INDEPENDENT CANDIDATE VERIFICATION: PASS")
