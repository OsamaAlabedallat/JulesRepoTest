# Preparing the TCIA PROSTATE-FUSED-MRI-PATHOLOGY Dataset

This document provides instructions on how to download and prepare the "PROSTATE-FUSED-MRI-PATHOLOGY" dataset from The Cancer Imaging Archive (TCIA) for use with this project.

## 1. Download the Data

1.  **Go to the TCIA dataset page:**
    [https://www.cancerimagingarchive.net/collection/prostate-fused-mri-pathology/](https://www.cancerimagingarchive.net/collection/prostate-fused-mri-pathology/)

2.  **Download the data:**
    You will need to use the NBIA Data Retriever to download the dataset. Follow the instructions on the TCIA website to install the tool and download the full collection.

## 2. Structure the Data

Once you have downloaded the data, you will need to organize it into a directory structure that is compatible with this project.

1.  **Create a `data` directory** at the root of this project, if you haven't already.

2.  **Organize the downloaded files** as follows:
    - Place all NIfTI files (`.nii.gz`) in a subdirectory, for example, `data/TCIA/mri/`.
    - Place all whole-slide image files (`.svs`) in another subdirectory, for example, `data/TCIA/wsi/`.

## 3. Create the Metadata CSV

After organizing the data, you need to create a `metadata.csv` file that points to the data files and contains the necessary information for the data loaders.

1.  **Create a new CSV file** named `metadata.csv` in a location of your choice (e.g., in the `data` directory).

2.  **Populate the CSV file** with the following columns:
    - `patient_id`: The unique identifier for each patient (e.g., `Prostate-001`).
    - `modality`: `mri` or `wsi`.
    - `path`: The relative path to the data file from your main `data` directory (e.g., `TCIA/mri/Prostate-001.nii.gz`).
    - `label`: The ground truth label. You will need to source this information from the clinical data provided with the TCIA dataset.

### Example CSV Structure

```csv
patient_id,modality,path,label
Prostate-001,mri,TCIA/mri/Prostate-001.nii.gz,1
Prostate-001,wsi,TCIA/wsi/Prostate-001.svs,1
Prostate-002,mri,TCIA/mri/Prostate-002.nii.gz,0
Prostate-002,wsi,TCIA/wsi/Prostate-002.svs,0
...
```

## 4. Update the Configuration

Finally, you will need to update the Hydra configuration to point to your new metadata file.

1.  **Open the relevant configuration file** in `src/prostate_multimodal/config/`.

2.  **Update the `data.metadata_path` parameter** to the path of your `metadata.csv` file.

You are now ready to run the training and evaluation pipelines with the TCIA dataset.
