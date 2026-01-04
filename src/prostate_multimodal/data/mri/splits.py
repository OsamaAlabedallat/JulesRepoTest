"""
Patient-level data splitting for MRI datasets.
"""
import numpy as np
from sklearn.model_selection import train_test_split

def train_val_test_split(patient_ids, test_size=0.2, val_size=0.2, random_state=42):
    """
    Splits patient IDs into train, validation, and test sets.
    """
    train_val_ids, test_ids = train_test_split(
        patient_ids, test_size=test_size, random_state=random_state
    )
    train_ids, val_ids = train_test_split(
        train_val_ids, test_size=val_size / (1 - test_size), random_state=random_state
    )
    return train_ids, val_ids, test_ids
