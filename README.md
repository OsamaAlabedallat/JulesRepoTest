# Prostate Cancer Multimodal Deep Learning for Risk Stratification

This repository contains the code for a multimodal deep learning project for prostate cancer risk stratification, using mpMRI and digital histopathology WSI data.

## Table of Contents

- [Features](#features)
- [Project-Structure](#project-structure)
- [Setup-and-Installation](#setup-and-installation)
- [Data-Preparation](#data-preparation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Testing](#testing)
- [Explainability-XAI-Limitations](#explainability-xai-limitations)
- [References](#references)

## Features

- **Multimodal Fusion:** Combines mpMRI and WSI data for improved risk stratification.
- **Multiple Fusion Strategies:** Implements early, intermediate (gated), and late fusion models.
- **Unimodal Training:** Supports training and evaluation of models on individual modalities.
- **Explainability (XAI):** Includes Grad-CAM for MRI and attention heatmaps for WSI to interpret model predictions.
- **Reproducibility:** Built with a focus on reproducibility, using patient-level data splitting, deterministic seeds, and a CI-enabled codebase.
- **Configurable:** Uses Hydra for flexible configuration of experiments.
- **Comprehensive Evaluation:** Provides a suite of evaluation metrics, including AUROC, F1-score, sensitivity/specificity, and ECE, along with reliability diagrams.

## Project Structure

```
├── .github/workflows/           # GitHub Actions CI configuration
├── scripts/
│   ├── prepare_public_data.md   # Instructions for preparing public data
│   └── example_commands.sh      # Example commands for training and evaluation
├── src/prostate_multimodal/
│   ├── config/                  # Hydra YAML configuration files
│   ├── data/                    # Data loading, processing, and pairing logic
│   ├── models/                  # Model architectures (encoders, fusion models, heads)
│   ├── train/                   # Training scripts (unimodal and multimodal)
│   ├── eval/                    # Evaluation scripts and metrics
│   ├── xai/                     # Explainability methods (Grad-CAM, attention maps)
│   └── utils/                   # Utility functions
├── tests/                       # Unit and smoke tests
├── .pre-commit-config.yaml      # Pre-commit hook configuration
├── pyproject.toml               # Project metadata and dependencies
└── README.md                    # This file
```

## Setup and Installation

### Prerequisites

- Python 3.11
- `libopenslide-dev` (or equivalent for your OS) for WSI support.
  - On Debian/Ubuntu: `sudo apt-get install libopenslide-dev`

### Installation Steps

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/prostate-multimodal.git
    cd prostate-multimodal
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install the project and its dependencies:**
    The `-e` flag installs the project in "editable" mode.
    ```bash
    pip install -e ".[dev]"
    ```

4.  **Set up pre-commit hooks:**
    This will ensure that your code is properly formatted and linted before each commit.
    ```bash
    pre-commit install
    ```

## Data Preparation

The project expects data to be organized in a specific way, with a central metadata file pointing to the data files.

1.  **Data Directory Structure:**
    Create a `data` directory (or a symlink to it) at the root of the project. This directory should contain the MRI and WSI data.

2.  **Metadata File:**
    Create a CSV file (e.g., `metadata.csv`) with the following columns:
    - `patient_id`: A unique identifier for each patient.
    - `modality`: The modality of the data (`mri` or `wsi`).
    - `path`: The relative path to the data file from the `data` directory.
    - `label`: The ground truth label (e.g., `0` for clinically insignificant, `1` for clinically significant).

3.  **Public Data:**
    For instructions on downloading and preparing the public TCIA "PROSTATE-FUSED-MRI-PATHOLOGY" dataset, please refer to the guide in `scripts/prepare_public_data.md`.

## Usage

### Training

Training is handled by the scripts in `src/prostate_multimodal/train/` and is configured using Hydra.

**Unimodal Training:**
```bash
python -m src.prostate_multimodal.train.train_unimodal modality=mri
python -m src.prostate_multimodal.train.train_unimodal modality=wsi
```

**Multimodal Training:**
```bash
python -m src.prostate_multimodal.train.train_multimodal fusion=early
python -m src.prostate_multimodal.train.train_multimodal fusion=intermediate
python -m src.prostate_multimodal.train.train_multimodal fusion=late
```

For a full list of example commands, see `scripts/example_commands.sh`.

### Evaluation

To evaluate a trained model, use the `evaluate.py` script:
```bash
python -m src.prostate_multimodal.eval.evaluate checkpoint_path=/path/to/your/model.ckpt
```

## Configuration

This project uses [Hydra](https://hydra.cc/) for configuration management. The configuration files are located in `src/prostate_multimodal/config/`. You can override any configuration parameter from the command line.

For example, to change the learning rate for a training run:
```bash
python -m src.prostate_multimodal.train.train_unimodal modality=mri learning_rate=1e-5
```

## Testing

To run the test suite, use `pytest`:
```bash
pytest
```

## Explainability (XAI) Limitations

**Warning:** The explainability methods provided in this repository (Grad-CAM and attention maps) are for research purposes only and should not be used for clinical decision-making. Post-hoc explanations of deep learning models can be unreliable and may not accurately reflect the model's underlying reasoning. For a deeper understanding of the challenges and limitations of these methods, please refer to the Saliency reliability benchmark paper listed in the references.

## References

- EAU Prostate Cancer Guideline (2024): [uroweb.org](https://uroweb.org/guidelines/prostate-cancer), [PubMed](https://pubmed.ncbi.nlm.nih.gov/38614820/)
- TCIA PROSTATE-FUSED-MRI-PATHOLOGY: [cancerimagingarchive.net](https://www.cancerimagingarchive.net/collection/prostate-fused-mri-pathology/)
- CLAIM 2024 Update: [doi.org/10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300)
- Saliency Reliability Benchmark (Nature Machine Intelligence 2022): [nature.com](https://www.nature.com/articles/s42256-022-00536-x)
