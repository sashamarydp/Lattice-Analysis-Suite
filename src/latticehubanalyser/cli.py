class MockState:
    """A simple container to rebuild the pipeline state from loaded data."""
    pass

import os
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path

# Core Tools
from .scaling import ImageScaleManager
from .lattice import DraggableLattice, generate_lattice_report_with_ref
from .averaging import InfiniteLatticeAuditor
from .detection import AutoAtomDetector 
from .hub import LatticeAnalysisHub

# Advanced Tools & Loader
from .loader import load_project_bundle
from .fft import launch_fft
from .fractional import convert_to_fractional_cell, verify_and_reconstruct
from .analysis import align_and_compare_refined
from .plotter import plot_thesis_lattice

class MainMenu:
    def __init__(self, root):
        self.root = root
        self.root.title("Lattice Hub Analyser")
        self.root.geometry("450x700")
        self.root.attributes("-topmost", True)
        
        self.work_dir = tk.StringVar(value=os.path.expanduser("~"))
        self.manager = None
        self.lattice_tool = None
        self.auditor = None
        self.detector = None
        self.editor = None

        # --- UI Layout ---
        tk.Label(root, text="Lattice Hub Analyser", font=("Helvetica", 14, "bold")).pack(pady=5)

        # Directory Selector
        frame_dir = tk.Frame(root)
        frame_dir.pack(fill=tk.X, padx=20, pady=5)
        tk.Label(frame_dir, text="Working Dir:", font=("Helvetica", 10, "bold")).pack(anchor="w")
        tk.Entry(frame_dir, textvariable=self.work_dir, state="readonly", width=35).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(frame_dir, text="Browse", command=self.set_directory).pack(side=tk.RIGHT, padx=5)

        # Top Buttons (Help & Loader)
        frame_top = tk.Frame(root)
        frame_top.pack(pady=5)
        tk.Button(frame_top, text="Guide / Help", width=18, bg="#FFD700", command=self.show_guide).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_top, text="Load Previous Project", width=18, bg="#FFA07A", command=self.run_loader).pack(side=tk.RIGHT, padx=5)

        tk.Frame(root, height=2, bd=1, relief=tk.SUNKEN).pack(fill=tk.X, padx=20, pady=5)

        # Core Pipeline
        tk.Button(root, text="1. Load & Scale Image", width=35, command=self.run_scaling).pack(pady=5)
        tk.Button(root, text="2. Pick & Report Lattice", width=35, command=self.run_lattice).pack(pady=5)
        tk.Button(root, text="3. Average & Tile Unit Cell", width=35, command=self.run_averaging).pack(pady=5)
        tk.Button(root, text="4. Auto-Detect Atoms", width=35, command=self.run_detection).pack(pady=5)
        tk.Button(root, text="5. Open Total Lattice Editor", width=35, bg="#87CEFA", command=self.run_editor).pack(pady=5)
        
        tk.Frame(root, height=2, bd=1, relief=tk.SUNKEN).pack(fill=tk.X, padx=20, pady=5)

        # Advanced Analysis
        tk.Label(root, text="Advanced Analysis", font=("Helvetica", 10, "bold")).pack()
        tk.Button(root, text="2D FFT Visualizer", width=35, command=launch_fft).pack(pady=2)
        tk.Button(root, text="Atomic Lattice Plotter", width=35, command=self.run_plotter).pack(pady=2)
        tk.Button(root, text="UC -> Fractional Coordinates", width=35, command=convert_to_fractional_cell).pack(pady=2)
        tk.Button(root, text="Fractional Visualizer", width=35, command=verify_and_reconstruct).pack(pady=2)
        tk.Button(root, text="Hungarian Match & RMSD", width=35, command=align_and_compare_refined).pack(pady=2)

        tk.Button(root, text="Exit", width=35, command=self.root.quit).pack(pady=10)

    def set_directory(self):
        new_dir = filedialog.askdirectory(initialdir=self.work_dir.get(), title="Select Working Directory")
        if new_dir:
            self.work_dir.set(new_dir)

    def show_guide(self):
        guide_text = (
            "Welcome to the Lattice Hub Analyser!\n\n"
            "1. Load & Scale: Select a .npy file, post-processed via Gwyddion Software, and set real-world scaling.\n"
            "2. Pick Lattice: Map the origin and 2 Bravais vectors.\n"
            "3. Average: Select cells to create a noise-reduced unit cell.\n"
            "4. Auto-Detect: Use intensity peaks to auto-map atoms.\n"
            "5. Editor: Refine atom mappings and export.\n\n"
            "Editor Controls: L-Click = Add | R-Click = Remove\n\n" \
            "Advanced Analysis:\nFFT, plotting, fractional coordinates, and RMSD comparisons from multiple fractional files.\n\nIf you find this tool useful, please cite it in your work!\nThank you. \n\n"
        )
        messagebox.showinfo("How to Use", guide_text)

    def run_loader(self):
        # Pass the working directory so the picker opens in a logical place
        data = load_project_bundle(self.work_dir.get())
        if not data:
            return
            
        # 1. Rebuild the Manager State
        self.manager = MockState()
        self.manager.image = data['org_img']
        self.manager.nm_per_pixel = data['meta']['nm_per_pixel']
        
        # 2. Rebuild the Lattice Tool State
        self.lattice_tool = MockState()
        self.lattice_tool.p0 = np.array([data['meta']['origin_x_px'], data['meta']['origin_y_px']])
        self.lattice_tool.p1 = self.lattice_tool.p0 + np.array([data['meta']['v1_x_px'], data['meta']['v1_y_px']])
        self.lattice_tool.p2 = self.lattice_tool.p0 + np.array([data['meta']['v2_x_px'], data['meta']['v2_y_px']])
        
        # 3. Rebuild the Auditor State
        self.auditor = MockState()
        self.auditor.final_parallelogram = data['avg_cell']
        self.auditor.recon = data['seamless_recon']
        self.auditor.v1 = np.array([data['meta']['v1_x_px'], data['meta']['v1_y_px']])
        self.auditor.v2 = np.array([data['meta']['v2_x_px'], data['meta']['v2_y_px']])
        self.auditor.min_v_offset = np.array([-data['meta']['anchor_x_px'], -data['meta']['anchor_y_px']])
        
        # 4. Rebuild the Detector State (if atoms were saved previously)
        if data['atom_df'] is not None and not data['atom_df'].empty:
            self.detector = MockState()
            self.detector.nm_per_pixel = data['meta']['nm_per_pixel']
            # Revert from [x, y] in nm back to [y, x] in pixels as the detector expects
            pts_nm = data['atom_df'][['x_nm', 'y_nm']].values
            self.detector.atoms_filtered = pts_nm[:, [1, 0]] / self.detector.nm_per_pixel
            
        messagebox.showinfo(
            "Project Loaded", 
            "Project successfully loaded into memory!\n\n"
            "You can now launch the Auto-Detector (Step 4) or the Total Editor (Step 5)."
        )

    def run_scaling(self):
        path = filedialog.askopenfilename(
            initialdir=self.work_dir.get(),
            title="Select an Averaged Unit Cell (.npy)",
            filetypes=[("Numpy files", "*.npy")]
        )
        if path:
            self.manager = ImageScaleManager(path)

    def run_lattice(self):
        if not self.manager:
            messagebox.showwarning("Missing Data", "Please run Step 1 first.")
            return
        self.lattice_tool = DraggableLattice(self.manager.image, self.manager.nm_per_pixel)

    def run_averaging(self):
        if not self.lattice_tool:
            messagebox.showwarning("Missing Data", "Please save a lattice in Step 2 first.")
            return
        self.auditor = InfiniteLatticeAuditor(self.lattice_tool)

    def run_detection(self):
        if not self.auditor or not hasattr(self.auditor, 'final_parallelogram'):
            messagebox.showwarning("Missing Data", "Please execute the average in Step 3 first.")
            return
        
        h, w = self.auditor.final_parallelogram.shape
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        pix_coords = np.vstack((x_grid.flatten(), y_grid.flatten())).T
        all_vecs = np.array([[0,0], self.auditor.v1, self.auditor.v1+self.auditor.v2, self.auditor.v2])
        rel_vertices = all_vecs - self.auditor.min_v_offset
        mask = Path(rel_vertices).contains_points(pix_coords).reshape(h, w)

        self.detector = AutoAtomDetector(self.auditor.final_parallelogram, self.manager.nm_per_pixel, self.auditor.v1, self.auditor.v2)

    def run_editor(self):
        if not self.auditor or not hasattr(self.auditor, 'recon'):
            messagebox.showwarning("Missing Data", "You must complete the averaging step to open the editor.")
            return
            
        p0 = self.lattice_tool.p0
        crop_offset_px = self.auditor.min_v_offset
        anchor_px = -crop_offset_px 

        meta = {
            'origin_x_px': p0[0], 'origin_y_px': p0[1],
            'v1_x_px': self.lattice_tool.p1[0] - p0[0], 'v1_y_px': self.lattice_tool.p1[1] - p0[1],
            'v2_x_px': self.lattice_tool.p2[0] - p0[0], 'v2_y_px': self.lattice_tool.p2[1] - p0[1],
            'anchor_x_px': anchor_px[0], 'anchor_y_px': anchor_px[1],
            'nm_per_pixel': self.manager.nm_per_pixel
        }

        atom_df = None
        if self.detector and len(self.detector.atoms_filtered) > 0:
            pts_nm = self.detector.atoms_filtered[:, [1, 0]] * self.detector.nm_per_pixel
            atom_df = pd.DataFrame(pts_nm, columns=['x_nm', 'y_nm'])

        # Saved to self to prevent garbage collection freezing
        self.editor = LatticeAnalysisHub(
            avg_cell=self.auditor.final_parallelogram, 
            org_img=self.manager.image, 
            seamless_recon=self.auditor.recon, 
            atom_df=atom_df, 
            meta=meta
        )

    def run_plotter(self):
        plot_thesis_lattice(
            atom_radius_nm=0.16, 
            plot_neighbors=True, 
            neighbor_radius_nm=3, 
            tight_crop=False, 
            crop_buffer_nm=0.3
        )

def main():
    root = tk.Tk()
    app = MainMenu(root)
    plt.ion() 
    root.mainloop()

if __name__ == "__main__":
    main()