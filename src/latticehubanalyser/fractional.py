import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import os
import tkinter as tk
from tkinter import filedialog, messagebox

def convert_to_fractional_cell():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    
    # 1. Select Atoms CSV individually
    atoms_path = filedialog.askopenfilename(
        title="Select unit_cell_atoms.csv", 
        filetypes=[("CSV Files", "*.csv")]
    )
    if not atoms_path:
        root.destroy()
        return

    # 2. Select Meta CSV individually
    meta_path = filedialog.askopenfilename(
        title="Select uc_meta.csv or lattice_metadata.csv", 
        filetypes=[("CSV Files", "*.csv")]
    )
    if not meta_path:
        root.destroy()
        return

    # 3. Load Data
    atoms_df = pd.read_csv(atoms_path)
    meta_df = pd.read_csv(meta_path)
    
    # 4. Define Basis Matrix
    v1 = np.array([meta_df['v1_x_nm'].iloc[0], meta_df['v1_y_nm'].iloc[0]])
    v2 = np.array([meta_df['v2_x_nm'].iloc[0], meta_df['v2_y_nm'].iloc[0]])
    
    A = np.array([v1, v2]).T
    A_inv = np.linalg.inv(A)
    
    # 5. Transform Coordinates
    coords = atoms_df[['x_nm', 'y_nm']].values
    fractional = np.dot(coords, A_inv.T)
    folded = np.mod(fractional, 1.0)
    
    # 6. Save Result (saves to the same folder as the atoms file)
    folder = os.path.dirname(atoms_path)
    save_path = os.path.join(folder, "fractional_atoms.csv")
    df_folded = pd.DataFrame(folded, columns=['frac_x', 'frac_y'])
    df_folded.to_csv(save_path, index=False)
    
    # 7. Success Message Pop-up
    success_msg = (
        f"Success! Fractional coordinates (0-1) saved to:\n{save_path}\n\n"
        f"Example of first 5 atoms:\n{df_folded.head().to_string()}"
    )
    messagebox.showinfo("Conversion Complete", success_msg)
    
    root.destroy()


def verify_and_reconstruct():
    # 1. Select the Fractional CSV
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(title="Select your fractional_atoms.csv")
    root.destroy()
    if not file_path: return

    folder = os.path.dirname(file_path)
    df_frac = pd.read_csv(file_path)
    
    # 2. Load Meta for the Real Bravais Vectors
    # Ensure this matches the filename saved by your Lattice Hub (uc_meta.csv or lattice_metadata.csv)
    meta_path = os.path.join(folder, "uc_meta.csv")
    if not os.path.exists(meta_path):
        meta_path = os.path.join(folder, "lattice_metadata.csv") # Fallback
        
    df_meta = pd.read_csv(meta_path)
    
    # Check if vectors are in nm or px and use nm
    v1 = np.array([df_meta['v1_x_nm'].iloc[0], df_meta['v1_y_nm'].iloc[0]])
    v2 = np.array([df_meta['v2_x_nm'].iloc[0], df_meta['v2_y_nm'].iloc[0]])

    # 3. Setup Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=120)

    # --- LEFT PLOT: Fractional Space (0 to 1) ---
    ax1.set_aspect('equal')
    ax1.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor='red', lw=2, ls='--'))
    
    # Use the column names from your output: frac_x and frac_y
    u, v = df_frac['frac_x'].values, df_frac['frac_y'].values
    ax1.scatter(u, v, s=30, color='#2c3e50', alpha=0.8, label='Basis')
    
    ax1.set_title("Fractional Unit Cell\n(Normalized Square)", fontweight='bold')
    ax1.set_xlim(-0.1, 1.1); ax1.set_ylim(-0.1, 1.1)
    ax1.grid(True, alpha=0.3)

    # --- RIGHT PLOT: Canonical Reconstruction (Physical nm) ---
    ax2.set_aspect('equal')
    
    # REFIXED SYNTAX: P = u*v1 + v*v2
    # We tile 3x3 so you can see the "Edge" atoms connect
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            # Shift the fractional coordinates by whole lattice units
            u_t = u + i
            v_t = v + j
            
            # Map back to physical nm space
            recon_x = u_t * v1[0] + v_t * v2[0]
            recon_y = u_t * v1[1] + v_t * v2[1]
            
            is_main = (i == 0 and j == 0)
            color = '#e67e22' if is_main else '#bdc3c7'
            alpha = 0.9 if is_main else 0.3
            ax2.scatter(recon_x, recon_y, s=30, color=color, alpha=alpha)

    # Draw the Parallelogram Boundary for the central cell
    pts = np.array([[0,0], v1, v1+v2, v2, [0,0]])
    ax2.plot(pts[:,0], pts[:,1], color='blue', lw=2, ls='--', label='Lattice Box')
    
    ax2.set_title("Canonical Reconstruction\n(Physical Parallelogram)", fontweight='bold')
    ax2.set_xlabel("nm"); ax2.set_ylabel("nm")
    
    # Tighten view around the main cell
    margin = 0.5
    ax2.set_xlim(min(0, v1[0], v2[0], v1[0]+v2[0]) - margin, max(0, v1[0], v2[0], v1[0]+v2[0]) + margin)
    ax2.set_ylim(min(0, v1[1], v2[1], v1[1]+v2[1]) - margin, max(0, v1[1], v2[1], v1[1]+v2[1]) + margin)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.show()


