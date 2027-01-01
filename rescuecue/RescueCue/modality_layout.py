"""Dataset498 physical storage -> explicitly named model views.

Changing a metadata label is NOT a conversion of an old cache/checkpoint.
This module never opens images and cannot certify raw modality identities.
"""
PHYSICAL_CHANNEL_NAMES = {"0": "T1", "1": "T2", "2": "T1c"}
STUDENT_MODALITIES = ("T1", "T2")
MODEL_MODALITIES = ("T1", "T1c", "T2")
LAYOUT_SCHEMA = "dataset498_semantic_layout_v5"


def resolve_channel_indices(channel_names, requested):
    if channel_names != PHYSICAL_CHANNEL_NAMES:
        raise ValueError("Dataset498 requires verified physical channels [T1,T2,T1c]")
    names = tuple(requested)
    if not names or len(set(names)) != len(names):
        raise ValueError("requested modality names must be unique and nonempty")
    lookup = {name: int(index) for index, name in channel_names.items()}
    if any(name not in lookup for name in names):
        raise ValueError("unknown requested modality")
    return tuple(lookup[name] for name in names)


def layout_binding():
    return {
        "schema": LAYOUT_SCHEMA,
        "physical_channel_names": dict(PHYSICAL_CHANNEL_NAMES),
        "student_modalities": list(STUDENT_MODALITIES),
        "student_physical_indices": list(resolve_channel_indices(PHYSICAL_CHANNEL_NAMES, STUDENT_MODALITIES)),
        "model_modalities": list(MODEL_MODALITIES),
        "model_physical_indices": list(resolve_channel_indices(PHYSICAL_CHANNEL_NAMES, MODEL_MODALITIES)),
    }
