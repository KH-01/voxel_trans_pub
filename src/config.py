"""
Configuration constants for the APT project.
Extracted from APT.md.
"""

# Grid / Voxel configuration
BOX_SIZE = 14.5       # Angstrom
GRID_RES = 0.5        # Angstrom
GRID_SIZE = 29        # 0 to 28 (BOX_SIZE / GRID_RES)

# Atom configuration
N_MAX = 550           # Max atoms per sample (including padding)
MAX_ELEMENT_Z = 118   # Periodic table max
PAD_Z_TOKEN = 120
MASK_Z_TOKEN = 121

# Vocabulary sizes
# 0..118 (elements) + special tokens. 
# Depending on implementation, max index might be 121, so vocab size must cover it.
# APT.md says: vocab_size = 122 (0~121)
MAX_Z_VOCAB_SIZE = 122 

# Model Architecture
D_MODEL = 256
NHEAD = 8
NUM_LAYERS = 12
DIM_FEEDFORWARD = 1024
DROPOUT = 0.1
COORD_EMBED_DIM = 64  # Internal dim for each coordinate (x, y, z) embedding

# Training
BATCH_SIZE = 128
LEARNING_RATE = 1e-4
EPOCHS = 50
MASK_PROB = 0.15
IGNORE_INDEX = PAD_Z_TOKEN

# Data
DATA_DIR = "data/cif"
