import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox

def load_project_bundle(initial_dir=None):
    """Loads files from a project folder, prompting manually if files are missing."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    
    folder_path = filedialog.askdirectory(initialdir=initial_dir, title="Select Project Folder to Load")
    if not folder_path:
        root.destroy()
        return None

    bundle = {}
    
    def safe_load_npy(filename, title):
        path = os.path.join(folder_path, filename)
        if not os.path.exists(path):
            messagebox.showinfo("File Missing", f"Could not find {filename}.\nPlease select it manually.")
            path = filedialog.askopenfilename(title=f"Select {title}", filetypes=[("Numpy files", "*.npy")])
        return np.load(path) if path and os.path.exists(path) else None

    def safe_load_csv(filename, title):
        path = os.path.join(folder_path, filename)
        if not os.path.exists(path):
            messagebox.showinfo("File Missing", f"Could not find {filename}.\nPlease select it manually.")
            path = filedialog.askopenfilename(title=f"Select {title}", filetypes=[("CSV files", "*.csv")])
        return pd.read_csv(path) if path and os.path.exists(path) else None

    try:
        # Load arrays
        bundle['avg_cell'] = safe_load_npy("unit_cell.npy", "Averaged Unit Cell")
        bundle['org_img'] = safe_load_npy("original_image.npy", "Original Image")
        bundle['seamless_recon'] = safe_load_npy("seamless_reconstruction.npy", "Seamless Reconstruction")
        
        # Load dataframes
        bundle['atom_df'] = safe_load_csv("atom_positions.csv", "Atom Positions")
        meta_df = safe_load_csv("lattice_metadata.csv", "Lattice Metadata")
        
        # Map metadata
        if meta_df is not None:
            bundle['meta'] = dict(zip(meta_df['parameter'], meta_df['value']))
        else:
            bundle['meta'] = None

        if bundle['avg_cell'] is None or bundle['meta'] is None:
            messagebox.showerror("Load Error", "Critical metadata or unit cell missing. Aborting.")
            root.destroy()
            return None
            
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load project bundle:\n{e}")
        root.destroy()
        return None
        
    root.destroy()
    return bundle