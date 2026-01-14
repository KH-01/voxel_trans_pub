import os
from ase.build import bulk
from src.config import DATA_DIR

def generate_zns_data(output_dir=DATA_DIR):
    """
    Generate ZnS CIF files (zincblende and wurtzite) for training.
    """
    print(f"Generating data in {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)

    # 1. 閃亜鉛鉱 (Zinc-blende: Cubic)
    zns_cubic = bulk('ZnS', 'zincblende', a=5.41)
    filename_cubic = os.path.join(output_dir, 'ZnS_zincblende.cif')
    zns_cubic.write(filename_cubic)
    print(f"Created {filename_cubic}")

    # 2. ウルツ鉱 (Wurtzite: Hexagonal)
    zns_hex = bulk('ZnS', 'wurtzite', a=3.82, c=6.26)
    filename_hex = os.path.join(output_dir, 'ZnS_wurtzite.cif')
    zns_hex.write(filename_hex)
    print(f"Created {filename_hex}")

if __name__ == "__main__":
    generate_zns_data()
