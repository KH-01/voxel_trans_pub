import os
import glob
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ase.io import read
import numpy as np

OUTPUT_HTML = "results/report.html"

def generate_dummy_log():
    """Generates dummy training log data."""
    epochs = np.arange(1, 51)
    # Simulate a nice loss curve
    loss = 15 * np.exp(-epochs / 10) + 8 + np.random.normal(0, 0.5, size=len(epochs))
    z_loss = 2.5 * np.exp(-epochs / 15) + 1.2 + np.random.normal(0, 0.1, size=len(epochs))
    
    df = pd.DataFrame({
        "epoch": epochs,
        "total_loss": loss,
        "z_loss": z_loss,
        "pos_loss": loss - z_loss
    })
    return df

def get_crystal_scatter(cif_path, name="Crystal"):
    """
    Reads a CIF file and returns a Plotly Scatter3d object.
    """
    if not os.path.exists(cif_path):
        print(f"Warning: {cif_path} not found.")
        return None

    try:
        atoms = read(cif_path)
    except Exception as e:
        print(f"Error reading {cif_path}: {e}")
        return None

    positions = atoms.get_positions()
    chemical_symbols = atoms.get_chemical_symbols()
    
    # Map elements to colors (simple mapping)
    unique_elements = list(set(chemical_symbols))
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan']
    color_map = {elem: colors[i % len(colors)] for i, elem in enumerate(unique_elements)}
    
    scatter_list = []
    
    for elem in unique_elements:
        indices = [i for i, s in enumerate(chemical_symbols) if s == elem]
        pos_subset = positions[indices]
        
        scatter = go.Scatter3d(
            x=pos_subset[:, 0],
            y=pos_subset[:, 1],
            z=pos_subset[:, 2],
            mode='markers',
            marker=dict(
                size=8,
                color=color_map[elem],
                opacity=0.8
            ),
            name=f"{name} - {elem}"
        )
        scatter_list.append(scatter)
        
    return scatter_list

def visualize_results():
    os.makedirs("results", exist_ok=True)
    
    # 1. Training Log (Dummy)
    # In a real scenario, we would parse a CSV here.
    df = generate_dummy_log()
    
    # 2. Crystal Structures
    # Find a ground truth file
    cif_files = glob.glob("data/cif/*.cif")
    gt_cif = cif_files[0] if cif_files else None
    
    # Find a generated file
    # Assuming main.py --mode generate outputs 'generated.cif' by default
    gen_cif = "generated.cif" 
    
    # --- Create Subplots ---
    # Rows: 1, Cols: 2
    # Left: Training Curve, Right: Crystals (Tabbed or overlay? Scatter3d doesn't play nice with 2D subplots easily in all versions,
    # but let's try a 1x2 layout with 'specs' including 'scene')
    
    fig = make_subplots(
        rows=2, cols=2,
        row_heights=[0.4, 0.6],
        specs=[[{"type": "xy", "colspan": 2}, None],
               [{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Training Loss", "Ground Truth Structure", "Generated Structure")
    )
    
    # A. Training Curve (Row 1, Col 1-2)
    fig.add_trace(
        go.Scatter(x=df["epoch"], y=df["total_loss"], mode='lines+markers', name='Total Loss'),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df["epoch"], y=df["z_loss"], mode='lines', name='Z Loss'),
        row=1, col=1
    )
    
    # B. Crystals (Row 2)
    # Ground Truth (Col 1)
    if gt_cif:
        scatters_gt = get_crystal_scatter(gt_cif, name="GT")
        if scatters_gt:
            for sc in scatters_gt:
                fig.add_trace(sc, row=2, col=1)
                
    # Generated (Col 2)
    if gen_cif and os.path.exists(gen_cif):
        scatters_gen = get_crystal_scatter(gen_cif, name="Gen")
        if scatters_gen:
             for sc in scatters_gen:
                fig.add_trace(sc, row=2, col=2)
    else:
        # If no generated file, maybe use another GT or placeholder
        print("No generated.cif found. Run generation first.")
    
    # Layout updates
    fig.update_layout(
        title_text="APT Training Report",
        height=900,
        showlegend=True
    )
    
    # Save
    fig.write_html(OUTPUT_HTML)
    print(f"Report saved to {OUTPUT_HTML}")

if __name__ == "__main__":
    visualize_results()
