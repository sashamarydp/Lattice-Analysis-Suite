import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, TextBox
import pandas as pd
import os
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

class LatticeAnalysisHub:
    def __init__(self, avg_cell, org_img, seamless_recon, atom_df, meta):
        plt.close('all')
        
        # 1. Data Setup
        self.image = np.nan_to_num(avg_cell)
        self.org_img = np.nan_to_num(org_img)
        self.seamless_bg = np.nan_to_num(seamless_recon)
        self.meta = meta
        self.scale = meta['nm_per_pixel']
                
        # 2. Coordinate Math
        v1_px = np.array([meta['v1_x_px'], meta['v1_y_px']])
        v2_px = np.array([meta['v2_x_px'], meta['v2_y_px']])
        self.v1_nm = v1_px * self.scale
        self.v2_nm = v2_px * self.scale
        
        all_vecs = np.array([[0,0], v1_px, v2_px, v1_px + v2_px])
        self.min_v = np.floor(np.min(all_vecs, axis=0)).astype(int)
        self.global_anchor_nm = (np.array([meta['origin_x_px'], meta['origin_y_px']]) + 
                                 self.min_v) * self.scale

        # 3. State
        self.atom_projections = {} 
        self.views = {"Unit Cell": True, "Seamless": True, "Original": False}
        self.show_uc_border = True
        self.uc_atom_size = 50 
        self.org_img_atom_size = 30
        
        self.widgets = {}
        self.axes_dict = {}
        self.ui_axes = [] 

        if atom_df is not None:
            self._load_atoms_from_df(atom_df)
        
        self.fig = plt.figure(figsize=(15, 9))
        self.update_plots()
        
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        plt.show(block=False)

    def _load_atoms_from_df(self, df):
        """Helper to clear current atoms and load from a dataframe."""
        self.atom_projections = {}
        for _, row in df.iterrows():
            self.add_atom_master(row['x_nm'], row['y_nm'])

    def add_atom_master(self, x_nm, y_nm):
        master_key = (round(x_nm, 6), round(y_nm, 6))
        projections = []
        R = 12 
        h_nm, w_nm = self.org_img.shape[0]*self.scale, self.org_img.shape[1]*self.scale
        
        for i in range(-R, R):
            for j in range(-R, R):
                shift = i * self.v1_nm + j * self.v2_nm
                px, py = x_nm + self.global_anchor_nm[0] + shift[0], y_nm + self.global_anchor_nm[1] + shift[1]
                if 0 <= px <= w_nm and 0 <= py <= h_nm:
                    projections.append((px, py))
        self.atom_projections[master_key] = projections

    def run_nb_analysis(self, event):
        """Finds neighbors within a user-defined range, considering 3x3 periodic tiling."""
        if not self.atom_projections:
            return

        # 1. Get User Input
        root = tk.Tk(); root.withdraw()
        prompt = simpledialog.askstring("NB Analysis", "Enter min and max distance (nm) separated by space\n(e.g., 0.2 0.5):")
        if not prompt: return
        try:
            d_min, d_max = map(float, prompt.split())
        except ValueError:
            messagebox.showerror("Error", "Please enter two valid numbers.")
            return

        # 2. Setup Tiling for Boundary Conditions
        masters = np.array(list(self.atom_projections.keys()))
        tiled_cloud = []
        # Tiling 3x3 ensures atoms on the edge see their neighbors across the border
        for i in [-1, 0, 1]:
            for j in [-1, 0, 1]:
                shift = i * self.v1_nm + j * self.v2_nm
                for m in masters:
                    tiled_cloud.append(m + shift)
        tiled_cloud = np.array(tiled_cloud)

        # 3. Calculate Neighbors
        nb_results = []
        for idx, atom in enumerate(masters):
            # Distance from current atom to all atoms in the 3x3 tiled cloud
            diffs = tiled_cloud - atom
            dists = np.sqrt(np.sum(diffs**2, axis=1))
            
            # Mask distances within the user range (ignore distance=0 which is the atom itself)
            mask = (dists >= d_min) & (dists <= d_max) & (dists > 1e-5)
            neighbors = tiled_cloud[mask]
            
            for nb in neighbors:
                nb_results.append({
                    'center_idx': idx,
                    'center_x': atom[0], 'center_y': atom[1],
                    'nb_x': nb[0], 'nb_y': nb[1],
                    'dist_nm': np.linalg.norm(atom - nb)
                })

        # 4. Save results
        df_nb = pd.DataFrame(nb_results)
        if messagebox.askyesno("Complete", f"Found {len(df_nb)} pairs. Save to CSV?"):
            save_path = filedialog.asksaveasfilename(defaultextension=".csv", title="Save NB Data")
            if save_path:
                df_nb.to_csv(save_path, index=False)
                print(f"Neighbor data saved to {save_path}")

    def on_click(self, event):
        if event.inaxes is None or event.inaxes in self.ui_axes: return
        ax_name = next((n for n, a in self.axes_dict.items() if a == event.inaxes), None)
        
        nearest_master, min_d = None, 1e6
        if ax_name == "Unit Cell":
            for k in self.atom_projections.keys():
                d = np.hypot(k[0]-event.xdata, k[1]-event.ydata)
                if d < min_d: min_d, nearest_master = d, k
        else:
            for k, projs in self.atom_projections.items():
                for px, py in projs:
                    d = np.hypot(px-event.xdata, py-event.ydata)
                    if d < min_d: min_d, nearest_master = d, k

        if event.button == 1 and ax_name == "Unit Cell":
            if min_d > 0.2:
                self.add_atom_master(event.xdata, event.ydata)
        elif event.button == 3 and nearest_master: 
            if min_d < 0.8:
                del self.atom_projections[nearest_master]

        self.update_plots()

    def setup_ui(self):
        self.ui_axes = []
        ax_check = plt.axes([0.02, 0.82, 0.12, 0.12], frameon=False)
        self.widgets['check'] = CheckButtons(ax_check, list(self.views.keys()), list(self.views.values()))
        self.widgets['check'].on_clicked(self._handle_view)
        
        ax_feat = plt.axes([0.14, 0.82, 0.1, 0.12], frameon=False)
        self.widgets['feat'] = CheckButtons(ax_feat, ['UC Border'], [self.show_uc_border])
        self.widgets['feat'].on_clicked(self._handle_feat)

        ax_uc_r = plt.axes([0.38, 0.90, 0.06, 0.03])
        self.widgets['uc_radius'] = TextBox(ax_uc_r, 'UC Size: ', initial=str(self.uc_atom_size))
        self.widgets['uc_radius'].on_submit(self._handle_uc_size)

        ax_org_r = plt.axes([0.38, 0.84, 0.06, 0.03])
        self.widgets['org_radius'] = TextBox(ax_org_r, 'Global Size: ', initial=str(self.org_img_atom_size))
        self.widgets['org_radius'].on_submit(self._handle_org_size)

        ax_save = plt.axes([0.60, 0.85, 0.07, 0.06])
        self.widgets['save'] = Button(ax_save, 'SAVE', color='#90EE90')
        self.widgets['save'].on_clicked(self.save_data)
        
        ax_import = plt.axes([0.68, 0.85, 0.07, 0.06])
        self.widgets['import'] = Button(ax_import, 'IMPORT', color='#87CEFA')
        self.widgets['import'].on_clicked(self.import_data)

        # NEIGHBOR ANALYZE Button
        ax_nb = plt.axes([0.76, 0.85, 0.09, 0.06])
        self.widgets['nb_btn'] = Button(ax_nb, 'NB ANALYZE', color='#FFD700')
        self.widgets['nb_btn'].on_clicked(self.run_nb_analysis)
        
        self.ui_axes = [ax_check, ax_feat, ax_uc_r, ax_org_r, ax_save, ax_import, ax_nb]

    def update_plots(self):
        self.fig.clear()
        self.setup_ui()
        active = [k for k, v in self.views.items() if v]
        if not active: 
            self.fig.canvas.draw_idle()
            return

        plt.subplots_adjust(top=0.78, bottom=0.1, left=0.05, right=0.95, wspace=0.2)
        for i, name in enumerate(active):
            ax = self.fig.add_subplot(1, len(active), i+1)
            self.axes_dict[name] = ax
            if name == "Unit Cell":
                display_data = np.where(self.image == 0, np.nan, self.image)
                ext = [0, self.image.shape[1]*self.scale, 0, self.image.shape[0]*self.scale]
                ax.imshow(display_data, cmap='afmhot', origin='lower', extent=ext)
            else:
                img = self.seamless_bg if name == "Seamless" else self.org_img
                v_min, v_max = np.percentile(img, [1, 99])
                w_nm, h_nm = self.org_img.shape[1]*self.scale, self.org_img.shape[0]*self.scale
                ax.imshow(img, cmap='afmhot', origin='lower', extent=[0, w_nm, 0, h_nm], vmin=v_min, vmax=v_max)
                if self.show_uc_border:
                    p, v1, v2 = self.global_anchor_nm, self.v1_nm, self.v2_nm
                    pts = np.array([p, p+v1, p+v1+v2, p+v2, p])
                    ax.plot(pts[:,0], pts[:,1], color='yellow', lw=2, ls='--', alpha=0.9)
            
            if self.atom_projections:
                cyan = "#00FFFF"
                if name == "Unit Cell":
                    pts = np.array(list(self.atom_projections.keys()))
                    ax.scatter(pts[:,0], pts[:,1], s=self.uc_atom_size, edgecolors=cyan, facecolors='none', zorder=10)
                else:
                    all_projs = np.array([p for sublist in self.atom_projections.values() for p in sublist])
                    ax.scatter(all_projs[:,0], all_projs[:,1], s=self.org_img_atom_size, color=cyan, alpha=0.4, zorder=5)
            ax.set_title(name, fontweight='bold')
            ax.set_aspect('equal')

        plt.figtext(0.48, 0.94, f"UC Atoms: {len(self.atom_projections)}", color='white', 
                    fontsize=12, fontweight='bold', ha='center', bbox=dict(facecolor='black', alpha=0.7))

        # Existing line for UC Atoms
        plt.figtext(0.48, 0.94, f"UC Atoms: {len(self.atom_projections)}", color='white', 
                    fontsize=12, fontweight='bold', ha='center', bbox=dict(facecolor='black', alpha=0.7))
        
        # NEW LINE: Click instructions at the bottom
        plt.figtext(0.5, 0.02, "L-Click: Add Atom | R-Click: Remove Atom", color='white', 
                    fontsize=12, fontweight='bold', ha='center', bbox=dict(facecolor='red', alpha=0.7))

        self.fig.canvas.draw_idle()

    def _handle_view(self, label): self.views[label] = not self.views[label]; self.update_plots()
    def _handle_feat(self, label): self.show_uc_border = not self.show_uc_border; self.update_plots()
    def _handle_uc_size(self, val): 
        try: self.uc_atom_size = float(val); self.update_plots()
        except: pass
    def _handle_org_size(self, val): 
        try: self.org_img_atom_size = float(val); self.update_plots()
        except: pass

    def save_data(self, event):
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        folder = filedialog.askdirectory(); root.destroy()
        if folder:
            masters = list(self.atom_projections.keys())
            pd.DataFrame(masters, columns=['x_nm', 'y_nm']).to_csv(os.path.join(folder, "unit_cell_atoms.csv"), index=False)
            all_tiled = [p for sublist in self.atom_projections.values() for p in sublist]
            pd.DataFrame(all_tiled, columns=['x_nm', 'y_nm']).to_csv(os.path.join(folder, "tiled_atoms.csv"), index=False)
            meta_data = {'v1_x_nm': [self.v1_nm[0]], 'v1_y_nm': [self.v1_nm[1]], 'v2_x_nm': [self.v2_nm[0]], 'v2_y_nm': [self.v2_nm[1]], 'nm_per_pixel': [self.scale]}
            pd.DataFrame(meta_data).to_csv(os.path.join(folder, "uc_meta.csv"), index=False)
            print(f"Saved to {folder}")

    def import_data(self, event):
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        file_path = filedialog.askopenfilename(title="Select atom CSV (x_nm, y_nm)"); root.destroy()
        if file_path:
            try:
                new_df = pd.read_csv(file_path)
                if 'x_nm' in new_df.columns and 'y_nm' in new_df.columns:
                    self._load_atoms_from_df(new_df)
                    self.update_plots()
                    print(f"Imported {len(new_df)} atoms.")
            except: pass