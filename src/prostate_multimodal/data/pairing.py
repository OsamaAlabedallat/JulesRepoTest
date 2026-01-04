"""
Utilities for pairing MRI and WSI data at the patient level.
"""
from typing import List, Dict, Any, Optional
import pandas as pd
from collections import defaultdict

def pair_data(
    metadata_df: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    Pairs MRI and WSI data at the patient level from a metadata DataFrame.

    The function handles cases where a patient may have only one modality.

    Args:
        metadata_df (pd.DataFrame): A DataFrame with patient information.
                                    Expected columns: 'patient_id', 'modality',
                                    'path', 'label', etc.

    Returns:
        List[Dict[str, Any]]: A list of dictionaries, where each dictionary
                              represents a patient and contains paths to their
                              MRI and WSI data, along with their label.
                              Example:
                              [
                                  {
                                      'patient_id': 'p001',
                                      'mri_path': '/path/to/mri.nii.gz',
                                      'wsi_path': '/path/to/wsi.svs',
                                      'label': 1
                                  },
                                  {
                                      'patient_id': 'p002',
                                      'mri_path': '/path/to/mri2.nii.gz',
                                      'wsi_path': None,
                                      'label': 0
                                  },
                                  ...
                              ]
    """
    paired_data = defaultdict(dict)

    for _, row in metadata_df.iterrows():
        patient_id = row['patient_id']
        modality = row['modality']
        path = row['path']
        label = row['label']

        paired_data[patient_id]['patient_id'] = patient_id
        paired_data[patient_id]['label'] = label
        if modality == 'mri':
            paired_data[patient_id]['mri_path'] = path
        elif modality == 'wsi':
            paired_data[patient_id]['wsi_path'] = path

    # Fill in missing modalities with None
    final_list = []
    for patient_id, data in paired_data.items():
        if 'mri_path' not in data:
            data['mri_path'] = None
        if 'wsi_path' not in data:
            data['wsi_path'] = None
        final_list.append(data)

    return final_list

def create_multimodal_dataset(paired_data: List[Dict[str, Any]], mri_dataset, wsi_dataset):
    # This is a conceptual placeholder for how the paired data could be used
    # to create a multimodal dataset. A custom PyTorch Dataset class would
    # be needed to handle the loading of both modalities.
    pass
