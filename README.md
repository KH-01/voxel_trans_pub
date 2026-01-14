# Atomic Positional Transformer (APT)

Refactored project for developing APT, a discrete learning model for local chemical environments using Transformer (BERT-like) architecture.

## Directory Structure

- `src/`: Source code
    - `model.py`: APT model definition
    - `dataset.py`: Data loading and processing
    - `trainer.py`: Training loop
    - `config.py`: Hyperparameters and constants
- `main.py`: CLI entry point
- `data/`: Place your CIF files here

## Usage

### Training

```bash
python main.py --mode train --data_dir ./data
```

### Generation

```bash
python main.py --mode generate --model_path apt_checkpoint.pth
```
