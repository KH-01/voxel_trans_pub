import argparse
import sys
import torch
import os
from src.trainer import train_corrected
from src.model import APT, generate_step_nadd
from src.create_data import generate_zns_data
from src.visualize_results import visualize_results
from src.config import D_MODEL, NHEAD, NUM_LAYERS, DATA_DIR, BOX_SIZE, GRID_RES
from ase import Atoms
from ase.io import write
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Atomic Positional Transformer (APT) CLI")
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'generate', 'setup', 'visualize'], help='Operation mode')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR, help='Directory containing CIF files for training')
    parser.add_argument('--model_path', type=str, default='apt_checkpoint.pth', help='Path to model checkpoint')
    parser.add_argument('--output_cif', type=str, default='generated.cif', help='Output CIF file name for generation')
    
    args = parser.parse_args()

    if args.mode == 'train':
        if not os.path.exists(args.data_dir):
            print(f"Error: Data directory '{args.data_dir}' not found.")
            print("Tip: Run with --mode setup to generate default data.")
            sys.exit(1)
        train_corrected(args.data_dir)

    elif args.mode == 'setup':
        generate_zns_data(args.data_dir)

    elif args.mode == 'generate':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load Model
        print(f"Loading model from {args.model_path}...")
        model = APT(d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS).to(device)
        
        if os.path.exists(args.model_path):
            state_dict = torch.load(args.model_path, map_location=device)
            # Handle DataParallel wrap if necessary
            if 'module.' in list(state_dict.keys())[0]:
                 new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                 state_dict = new_state_dict
            model.load_state_dict(state_dict)
        else:
             print(f"Warning: Checkpoint {args.model_path} not found. Using random weights for demonstration.")
        
        print("Starting generation...")
        generated_atoms = generate_step_nadd(model, device)
        
        print(f"Generated {len(generated_atoms)} atoms.")
        print(f"Samples: {generated_atoms[:5]} ...")
        
        # Save to CIF
        # generated_atoms format: list of (z, nx, ny, nz)
        zs = [a[0] for a in generated_atoms]
        nx = [a[1] for a in generated_atoms]
        ny = [a[2] for a in generated_atoms]
        nz = [a[3] for a in generated_atoms]
        
        # Convert to real coordinates
        # coords = (inside_pos / grid_res)
        # positions = shifted_pos - half_box
        # shifted_pos = coords * grid_res
        
        half_box = BOX_SIZE / 2.0
        
        real_x = (np.array(nx) * GRID_RES) - half_box
        real_y = (np.array(ny) * GRID_RES) - half_box
        real_z = (np.array(nz) * GRID_RES) - half_box
        
        positions = np.column_stack([real_x, real_y, real_z])
        
        atoms = Atoms(numbers=zs, positions=positions)
        
        # Filter out special tokens or empty atoms (Z=0, PAD, MASK) just in case
        del atoms[[atom.index for atom in atoms if atom.number == 0 or atom.number >= 119]]
        
        output_path = args.output_cif
        write(output_path, atoms)
        print(f"Saved generated structure to {output_path}")

    elif args.mode == 'visualize':
        visualize_results()

if __name__ == "__main__":
    main()
