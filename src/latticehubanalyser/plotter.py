import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.colors as mcolors
import tkinter as tk
from tkinter import filedialog
import os

def lerp_color(c1, c2, factor):
    rgb1 = np.array(mcolors.to_rgb(c1))
    rgb2 = np.array(mcolors.to_rgb(c2))
    return mcolors.to_hex(rgb1 + (rgb2 - rgb1) * factor)

def draw_shaded_atom(ax, center, radius, color, z_base):
    n_steps = 15
    highlight = '#ffffff'
    for s in range(n_steps):
        factor = s / n_steps
        r = radius * (1 - factor * 0.85)
        offset = factor * radius * 0.4
        curr_pos = (center[0] - offset, center[1] + offset)
        curr_color = lerp_color(color, highlight, factor**1.3)
        ax.add_patch(Circle(curr_pos, r, color=curr_color, lw=0, zorder=z_base + s))

def plot_thesis_lattice(atom_radius_nm=0.12, plot_neighbors=True, neighbor_radius_nm=1.5, 
                        tight_crop=True, crop_buffer_nm=0.2):
    """
    tight_crop: If True, crops to the primary unit cell. If False, crops to show all neighbors.
    crop_buffer_nm: Extra padding around the final visible atoms.
    """
    # 1. Load Files
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(title="Select unit_cell_atoms.csv")
    root.destroy()
    if not file_path: return
    
    df_uc = pd.read_csv(file_path)
    folder = os.path.dirname(file_path)
    
    meta_path = os.path.join(folder, "uc_meta.csv")
    if not os.path.exists(meta_path):
        print("Meta file missing."); return
    
    m_df = pd.read_csv(meta_path)
    v1 = np.array([m_df['v1_x_nm'].iloc[0], m_df['v1_y_nm'].iloc[0]])
    v2 = np.array([m_df['v2_x_nm'].iloc[0], m_df['v2_y_nm'].iloc[0]])

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    ax.set_aspect('equal')
    ax.set_axis_off()

    # 3. Data Prep
    uc_coords = df_uc[['x_nm', 'y_nm']].values
    all_drawn_coords = [uc_coords] # Track everything drawn for auto-cropping

    # 4. Render Neighbors
    if plot_neighbors:
        neighbor_color = "#2a84ec" 
        neighbor_list = []
        
        # Determine search range based on requested radius vs lattice vector length
        search_range = int(np.ceil(neighbor_radius_nm / min(np.linalg.norm(v1), np.linalg.norm(v2)))) + 1
        
        for i in range(-search_range, search_range + 1):
            for j in range(-search_range, search_range + 1):
                if i == 0 and j == 0: continue 
                
                offset = i * v1 + j * v2
                for atom_pos in uc_coords:
                    neighbor_pos = atom_pos + offset
                    min_dist_to_uc = np.min(np.linalg.norm(uc_coords - neighbor_pos, axis=1))
                    
                    if min_dist_to_uc < neighbor_radius_nm:
                        draw_shaded_atom(ax, neighbor_pos, atom_radius_nm, neighbor_color, z_base=10)
                        neighbor_list.append(neighbor_pos)
        
        if neighbor_list:
            all_drawn_coords.append(np.array(neighbor_list))

    # 5. Render Primary Unit Cell Atoms
    primary_color = '#2f3640' 
    for pt in uc_coords:
        draw_shaded_atom(ax, pt, atom_radius_nm, primary_color, z_base=100)

    # 6. Flexible Cropping Logic
    if tight_crop:
        # Crop only to the dark atoms
        base_coords = uc_coords
    else:
        # Crop to everything we just drew
        base_coords = np.vstack(all_drawn_coords)

    min_x, max_x = np.min(base_coords[:,0]), np.max(base_coords[:,0])
    min_y, max_y = np.min(base_coords[:,1]), np.max(base_coords[:,1])
    
    ax.set_xlim(min_x - crop_buffer_nm, max_x + crop_buffer_nm)
    ax.set_ylim(min_y - crop_buffer_nm, max_y + crop_buffer_nm)

    plt.tight_layout(pad=0)
    
    # Save Outputs
    suffix = "_tight" if tight_crop else "_wide"
    out_path = os.path.join(folder, f"lattice_plot{suffix}")
    plt.savefig(f"{out_path}.png", bbox_inches='tight', transparent=True, dpi=600)
    plt.savefig(f"{out_path}.pdf", bbox_inches='tight', transparent=True)
    
    print(f"Exported {suffix} PDF and PNG to: {folder}")
    plt.show()