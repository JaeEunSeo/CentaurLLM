"""Participant-grouped internal SAE training/validation partitioning."""
from __future__ import annotations
import random
import numpy as np

def grouped_train_validation_indices(metadata, validation_fraction=.1, seed=42,
                                     group_column="participant_group_id"):
    """Return row indices without splitting a participant group.

    This is an internal partition of the outer SAE Training split; it does not
    modify the established four-way research split.
    """
    if not 0 < validation_fraction < .5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    if group_column not in metadata:
        raise ValueError(f"Metadata is missing {group_column}")
    if "split" in metadata and set(metadata["split"].astype(str))!={"SAE Training"}:
        raise ValueError("Internal SAE validation partition accepts the outer SAE Training split only")
    groups=metadata[group_column].astype(str).to_numpy()
    if np.any((groups=="")|(groups=="nan")):
        raise ValueError("Participant group IDs must be present for every activation row")
    unique=sorted(set(groups.tolist()))
    if len(unique)<2:
        raise ValueError("At least two participant groups are required for an internal validation split")
    n_val=max(1,min(len(unique)-1,round(len(unique)*validation_fraction)))
    rng=random.Random(seed);shuffled=unique.copy();rng.shuffle(shuffled)
    val_groups=set(shuffled[:n_val])
    val=np.flatnonzero(np.isin(groups,list(val_groups)))
    train=np.flatnonzero(~np.isin(groups,list(val_groups)))
    if set(groups[train]) & set(groups[val]):
        raise RuntimeError("Participant-group leakage in internal SAE split")
    return train,val
