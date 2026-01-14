# Atomic Positional Transformer (APT)

Refactored project for developing APT, a discrete learning model for local chemical environments using Transformer (BERT-like) architecture.

## Directory Structure

- `src/`: Source code
    - `model.py`: APT model definition
    - `dataset.py`: Data loading and processing
    - `trainer.py`: Training loop
    - `config.py`: Hyperparameters and constants
    - `create_data.py`: ZnS data generation script
    - `visualize_results.py`: Visualization script
- `main.py`: CLI entry point
- `data/`: Place your CIF files here

## Usage

You can run the full pipeline using the following commands.

### 1. Data Setup
Generate the training data (ZnS CIF files) automatically.
```bash
python main.py --mode setup
```
This will create `data/cif/ZnS_zincblende.cif` and `ZnS_wurtzite.cif`.

### 2. Training
Train the model using the generated data.
```bash
python main.py --mode train --data_dir data/cif
```
Checkpoints will be saved as `apt_checkpoint_epoch_X.pth`.

### 3. Generation
Generate new crystal structures using a trained checkpoint.
```bash
python main.py --mode generate --model_path apt_checkpoint_epoch_50.pth --output_cif generated.cif
```

### 4. Visualization
Visualize the training results (Loss curve) and the generated crystal structures (3D plot).
```bash
python main.py --mode visualize
```
This will generate `results/report.html`. Open this file in your browser to view the report.
