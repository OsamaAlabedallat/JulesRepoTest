"""
Tests for patient-level data splitting.
"""
import numpy as np
from src.prostate_multimodal.data.mri.splits import train_val_test_split

def test_patient_level_splitting_no_leakage():
    """
    Tests that there is no patient leakage between train, val, and test sets.
    """
    patient_ids = [f"patient_{i}" for i in range(100)]
    train_ids, val_ids, test_ids = train_val_test_split(patient_ids)

    # Convert to sets for easy intersection checking
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    # Assert that there is no overlap between the sets
    assert len(train_set.intersection(val_set)) == 0, "Overlap between train and val sets"
    assert len(train_set.intersection(test_set)) == 0, "Overlap between train and test sets"
    assert len(val_set.intersection(test_set)) == 0, "Overlap between val and test sets"

def test_patient_level_splitting_completeness():
    """
    Tests that all patients are assigned to a set.
    """
    patient_ids = [f"patient_{i}" for i in range(100)]
    train_ids, val_ids, test_ids = train_val_test_split(patient_ids)

    # Check that the total number of patients is conserved
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(patient_ids), "Mismatch in total number of patients"

    # Check that all original patients are in one of the splits
    all_split_ids = set(train_ids) | set(val_ids) | set(test_ids)
    assert all_split_ids == set(patient_ids), "Not all patients were assigned to a split"
