"""Train-only five-field encoder for offline annotation diagnostics.

Not a production inference encoder. Gold reasoning must not be
treated as a robot policy input without a validated non-oracle source.
"""

import json

FIELDS = ("q", "e", "rho", "u", "g")
UNKNOWN = "<unk>"


def five_fields(annotation):
    r = annotation["reasoning"]

    result = {
        "q": r["q"],
        "e": r["e"],
        "rho": [
            r["rho"]["subject"],
            r["rho"]["relation"],
            r["rho"]["reference"],
        ],
        "u": [
            r["u"]["arm_intention"],
            r["u"]["gripper_intention"],
        ],
        "g": r["g"],
    }

    for value in result.values():
        components = value if isinstance(value, list) else [value]
        if not all(isinstance(x, str) and x for x in components):
            raise ValueError("Invalid semantic component")

    return result


def canonical(value):
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return value


def component_masks(annotation):
    r = annotation["reasoning"]

    values = {
        "q": r["q"],
        "e": r["e"],
        "rho_subject": r["rho"]["subject"],
        "rho_relation": r["rho"]["relation"],
        "rho_reference": r["rho"]["reference"],
        "u_arm": r["u"]["arm_intention"],
        "u_gripper": r["u"]["gripper_intention"],
        "g": r["g"],
    }

    return {k: value != "uncertain" for k, value in values.items()}


class FiveFieldSemanticEncoder:
    """Deterministic categorical encoder fitted on TRAIN references only."""

    def __init__(self, vocabularies):
        if set(vocabularies) != set(FIELDS):
            raise ValueError("Exactly five semantic fields required")

        self.vocabularies = {}

        for field in FIELDS:
            vocabulary = list(vocabularies[field])

            if not vocabulary or vocabulary[0] != UNKNOWN:
                raise ValueError("Vocabulary must reserve ID 0 for <unk>")

            if len(vocabulary) != len(set(vocabulary)):
                raise ValueError("Duplicate categorical entry")

            self.vocabularies[field] = vocabulary

        self.lookups = {
            field: {token: i for i, token in enumerate(values)}
            for field, values in self.vocabularies.items()
        }

    @classmethod
    def fit_train_only(cls, annotations, split_map):
        values = {field: set() for field in FIELDS}
        count = 0

        for annotation in annotations:
            episode = (
                f"{annotation['task_file']}::"
                f"{annotation['episode_id']}"
            )

            if episode not in split_map:
                raise ValueError("Episode missing from split manifest")

            if split_map[episode] != "train":
                continue

            if annotation.get("accepted_ground_truth") is not True:
                raise ValueError("Unapproved TRAIN annotation")

            if not annotation["researcher_approval"]["approval_confirmed"]:
                raise ValueError("Missing researcher approval")

            for field, value in five_fields(annotation).items():
                token = canonical(value)

                if token == UNKNOWN:
                    raise ValueError("Reserved unknown token in annotations")

                values[field].add(token)

            count += 1

        if not count:
            raise ValueError("No approved TRAIN references")

        vocabularies = {
            field: [UNKNOWN] + sorted(values[field])
            for field in FIELDS
        }

        return cls(vocabularies)

    @property
    def vocab_sizes(self):
        return tuple(len(self.vocabularies[f]) for f in FIELDS)

    def encode_approved_reference(
        self, annotation, *, offline_gold_diagnostic=False
    ):
        if offline_gold_diagnostic is not True:
            raise PermissionError(
                "Gold reasoning inputs are restricted to offline diagnostics"
            )

        if annotation.get("accepted_ground_truth") is not True:
            raise ValueError("Annotation is not approved")

        if not annotation["researcher_approval"]["approval_confirmed"]:
            raise ValueError("Missing researcher approval")

        semantic = five_fields(annotation)
        masks = component_masks(annotation)

        ids = []
        unseen = []

        for field in FIELDS:
            token = canonical(semantic[field])
            index = self.lookups[field].get(token, 0)
            ids.append(index)

            if index == 0:
                unseen.append(field)

        return {
            "packet_id": annotation["packet_id"],
            "reasoning_ids": ids,
            "component_masks": masks,
            "unknown_fields": unseen,
            "offline_gold_reference_only": True,
            "training_input_approved": False,
        }
