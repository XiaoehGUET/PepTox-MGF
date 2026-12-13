# PepTox-MGF: Interpretable Gated Fusion of Structural and Sequence Features for Peptide Toxicity Prediction

This repository contains the official implementation of **PepTox-MGF**, a deep learning framework for peptide toxicity prediction that integrates handcrafted biochemical descriptors with ESM2 sequence embeddings and ESMFold-predicted 3D structures through an adaptive gated fusion mechanism.

## Features
- Dual‑branch architecture: handcrafted features + structural graphs
- Hierarchical graph encoder combining EGNN and GENConv layers
- Adaptive gated fusion for dynamic modality weighting
- Multi‑level interpretability (SHAP, Integrated Gradients, gate analysis)
- State‑of‑the‑art performance on multiple benchmark datasets

## Requirements

Create a conda environment and install dependencies:

```bash
conda create -n peptox python=3.10
conda activate peptox
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118   # adjust CUDA version
pip install torch-geometric
pip install transformers
pip install biopython
pip install xgboost scikit-learn pandas numpy tqdm
pip install joblib
```

**Additional requirements**:  

- For ESM2 and ESMFold, download the pre‑trained models from HuggingFace:
  - `facebook/esm2_t33_650M_UR50D`
  - `facebook/esmfold_v1`

Place them in local directories and update the paths in `Embedings_Structures.py` (`esm2_path` and `esmfold_path`).

## Data Preparation

### Input FASTA Format
Each sequence entry must have an ID ending with `|0` (non‑toxic) or `|1` (toxic). Example:
```
>pep_1|1
CDEFGHNPQRSTVWYIAKLM
>pep_2|0
STVWYACDEFGHIKLMNPQR
```

### Directory Structure
Create the following folders:
```
project/
├── Datasets/                     # place your FASTA files here
│   ├── train_data.fasta
│   ├── test1.fasta
│   └── test2.fasta
├── features/
│   ├── graph_features/           # intermediate PKL files
│   └── handcrafted_features/     # processed feature files
├── graph_data/                   # final graph .pt files
├── Embedings_Structures.py
├── Graph_data.py
├── handcrafted_features.py
├── model.py
└── train.py
```

## Step‑by‑Step Usage

### 1. Extract ESM2 Embeddings and Predict Structures
Run `Embedings_Structures.py`. This will:
- Load ESM2 and ESMFold models.
- For each sequence, extract residue‑level embeddings (`esm2_embedding`) and Cα coordinates + pLDDT scores from ESMFold.
- Save a pickle file per split (train/test1/test2) under `features/graph_features/`.

**Modify paths** in the `Config` class inside the script before running.

```bash
python Embedings_Structures.py
```

### 2. Build Graph Data
Run `Graph_data.py`. It reads the pickle files, constructs residue graphs based on Cα distance (< 8 Å), adds RBF‑encoded edge features and sinusoidal positional encodings, and saves PyTorch Geometric `Data` objects as a list in `graph_data/*_graphs.pt`.

```bash
python Graph_data.py
```

### 3. Extract and Select Handcrafted Features
Run `handcrafted_features.py`. This script:
- Extracts AAC, DPC, CKSAAP, CTD, PAAC, QSO descriptors using the custom `iFeature` module.
- Trains an XGBoost classifier on the training set to select features with importance > 0.
- Standardizes the selected features using `StandardScaler`.
- Saves:
  - `train_hand_selected.npy`, `test1_hand_selected.npy`, `test2_hand_selected.npy`
  - Corresponding labels (`*_labels.npy`)
  - `hand_feature_idx.npy`, `hand_feature_names.txt`, `hand_scaler.pkl`

```bash
python handcrafted_features.py
```

### 4. Train the Model
Run `train.py`. It will:
- Load graph data from `graph_data/` and handcrafted features from `features/handcrafted_features/`.
- Split the training set into train/validation (80/20) stratified by label.
- Train the `DuoToxNet` model with Focal Loss (alpha=[0.3,0.7], gamma=2.0) and AdamW optimizer.
- Perform early stopping based on validation MCC (patience=30).
- Save the best model as `final_best_model.pt`.
- Evaluate on Test1 and Test2 at each epoch and print metrics.

You can adjust hyperparameters (learning rate, batch size, etc.) directly in the script.

```bash
python train.py
```

## Output Files
- **Graph data**: `graph_data/train_graphs.pt`, `test1_graphs.pt`, `test2_graphs.pt`
- **Handcrafted features**: `.npy` files in `features/handcrafted_features/`
- **Trained model**: `final_best_model.pt`
- **Training log**: `print_log.txt` (appended each epoch)

## Customization
- **Distance threshold**: Modify `distance_threshold` in `Graph_data.py` Config.
- **Graph encoder layers**: Adjust `num_equiv_layers` and `num_inv_layers` in `model.py` `HybridEquivariantEncoder`.
- **Fusion type**: Change `fusion_type` in `DuoToxNet` (`'gate'`, `'add'`, or `'concat'`).
- **Loss function**: Switch between Focal Loss and CrossEntropy in `train.py` by commenting/uncommenting.

## Reproducibility
All random seeds are set in the scripts (seed=42). For exact reproduction of the paper results, use the provided hyperparameters and the same dataset splits.

## License
This project is released for academic research purposes only. Please contact the authors for commercial use.

---

**Note**: The code requires significant GPU memory (recommended ≥ 24 GB) for ESMFold inference and training. For CPU-only usage, change `device` to `"cpu"` in the config files, but this will be extremely slow.

For questions or issues, please open an issue on GitHub or contact the corresponding author.