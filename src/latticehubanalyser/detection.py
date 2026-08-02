from matplotlib.widgets import Button, TextBox, CheckButtons, Slider
import numpy as np
from matplotlib.path import Path
from matplotlib import patheffects
from skimage.feature import peak_local_max
import matplotlib.pyplot as plt
import pandas as pd
import os
import time
from tkinter import filedialog, Tk

class AtomPickerRestored:
    def __init__(self, avg_image, tool_obj, min_v, img_name="Lattice_Sample"):
        self.image = avg_image
        self.p0, self.v1, self.v2, self.min_v = tool_obj.p0, tool_obj.v1, tool_obj.v2, min_v
        self.img_name = img_name
        self.atoms = []
        self.texts = []

        # Assuming nm_per_pixel is in tool_obj; adjust if it's elsewhere
        self.nm_per_pixel = tool_obj.nm_per_pixel 
        self.atom_radius_nm = 0.1  # Default radius in nm
        self.min_dist_nm = 0.2     # Default min distance in nm
        self.atom_alpha = 0.5
        self.enforce_dist = False
        
        # Adjust plot to make room for boxes on the right or bottom
        #plt.subplots_adjust(bottom=0.25, right=0.85)
        
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        plt.subplots_adjust(bottom=0.2)
        #self.ax.imshow(self.image, cmap='afmhot', origin='lower')
        # In AtomPickerRestored __init__
        h, w = self.image.shape
        nm_extent = [0, w * self.nm_per_pixel, 0, h * self.nm_per_pixel]
        self.ax.imshow(self.image, cmap='afmhot', origin='lower', extent=nm_extent)
        self.ax.set_title("L-Click: Add | R-Click: Delete Point | 'p': Snap LAST Atom")
        
        self.scatter = self.ax.scatter([], [], color='cyan', s=50, edgecolors='white', zorder=10)
        
        # Alpha Slider
        ax_alpha = plt.axes([0.87, 0.3, 0.1, 0.03])
        self.sld_alpha = Slider(ax_alpha, 'Alpha', 0.0, 1.0, valinit=self.atom_alpha)
        self.sld_alpha.on_changed(self.update_alpha)

        # Save Button
        ax_save = plt.axes([0.35, 0.05, 0.3, 0.07])
        self.btn_save = Button(ax_save, 'CHOOSE FOLDER & SAVE', color='#90EE90')
        self.btn_save.on_clicked(self.save_data)
        
        # Atom Radius Box
        ax_radius = plt.axes([0.87, 0.6, 0.1, 0.04])
        self.txt_radius = TextBox(ax_radius, 'Radius (nm): ', initial=str(self.atom_radius_nm))
        self.txt_radius.on_submit(self.update_radius)

        # Min Distance Box
        ax_dist = plt.axes([0.87, 0.5, 0.1, 0.04])
        self.txt_dist = TextBox(ax_dist, 'Min Dist (nm): ', initial=str(self.min_dist_nm))
        self.txt_dist.on_submit(self.update_min_dist)

        # Enforce Checkbox
        ax_check = plt.axes([0.87, 0.4, 0.1, 0.08], frameon=False)
        self.check = CheckButtons(ax_check, ['Enforce'], [False])
        self.check.on_clicked(self.toggle_enforce)

        self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        self.fig.canvas.mpl_connect('key_press_event', self.onkey)
        plt.show(block=False)

    def onclick(self, event):
        if event.inaxes != self.ax: return
        if event.button == 1: # Left Click
            new_atom = np.array([event.xdata, event.ydata])
            
            if self.enforce_dist and self.atoms:
                # Both 'atoms' and 'new_atom' are now in Nanometers
                dists = np.linalg.norm(np.array(self.atoms) - new_atom, axis=1)
                if np.any(dists < self.min_dist_nm):
                    print(f"Too close! Must be > {self.min_dist_nm}nm")
                    return
        
            self.atoms.append([event.xdata, event.ydata])
            self.update_plot()

        elif event.button == 3 and self.atoms: # Right Click: Delete Nearest
            click = np.array([event.xdata, event.ydata])
            dists = [np.linalg.norm(click - np.array(a)) for a in self.atoms]
            # Threshold for deletion also needs to be in nm (e.g., radius of 5 pixels)
            if np.min(dists) < (5 * self.nm_per_pixel): 
                self.atoms.pop(np.argmin(dists))
            self.update_plot()

    def onkey(self, event):
        if event.key == 'p' and self.atoms:
            last = self.atoms[-1] # This is in NM
            # Convert NM back to Pixels to look at the image array
            ix = int(round(last[0] / self.nm_per_pixel))
            iy = int(round(last[1] / self.nm_per_pixel))
            
            r = 4
            win = self.image[max(0,iy-r):iy+r+1, max(0,ix-r):ix+r+1]
            if win.size > 0:
                ly, lx = np.unravel_index(np.argmax(win), win.shape)
                # Convert snapped pixel back to NM
                new_x = (max(0,ix-r) + lx) * self.nm_per_pixel
                new_y = (max(0,iy-r) + ly) * self.nm_per_pixel
                self.atoms[-1] = [new_x, new_y]
            self.update_plot()

    def save_data(self, event, folder=None):
        if folder is None:
            # Open directory picker
            root = Tk(); root.withdraw(); root.attributes("-topmost", True)
            folder = filedialog.askdirectory(title="Select Save Directory")
            root.destroy()
            
            if not folder: return
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        prefix = f"{self.img_name}_{timestamp}"
        
        # 1. Save Atoms (relative to the unit cell crop)
        pd.DataFrame(self.atoms, columns=['x', 'y']).to_csv(
            os.path.join(folder, f"{prefix}_atoms.csv"), index=False)
            
        # 2. Save Bravais Metadata (essential for linking back to original image)
        meta = {
            'p0_x': [self.p0[0]], 'p0_y': [self.p0[1]],
            'v1_x': [self.v1[0]], 'v1_y': [self.v1[1]],
            'v2_x': [self.v2[0]], 'v2_y': [self.v2[1]],
            'crop_offset_x': [self.min_v[0]], 'crop_offset_y': [self.min_v[1]]
        }
        pd.DataFrame(meta).to_csv(os.path.join(folder, f"{prefix}_bravais.csv"), index=False)
        print(f"Export successful to {folder}")

    def update_alpha(self, val):
        self.atom_alpha = val
        # We don't need to rebuild the whole plot, 
        # just update the scatter object's alpha directly
        self.scatter.set_alpha(self.atom_alpha)
        self.fig.canvas.draw_idle()

    def update_radius(self, text):
        try:
            self.atom_radius_nm = float(text)
            self.update_plot()
        except ValueError: print("Invalid radius")

    def update_min_dist(self, text):
        try: self.min_dist_nm = float(text)
        except ValueError: print("Invalid distance")

    def toggle_enforce(self, label):
        self.enforce_dist = not self.enforce_dist

    def update_plot(self):
        from matplotlib import patheffects
        
        if self.atoms:
            self.scatter.set_offsets(self.atoms)
            self.scatter.set_zorder(5)
            self.scatter.set_alpha(self.atom_alpha) # Ensure alpha is applied
            
            # Use your existing points-per-nm logic for marker_size here
            ppd = 72./self.fig.dpi
            trans = self.ax.transData.transform
            s_px = np.linalg.norm(trans([1, 0]) - trans([0, 0]))
            pts_per_nm = s_px * ppd
            marker_size = (self.atom_radius_nm * 2 * pts_per_nm) ** 2
            
            self.scatter.set_sizes([marker_size] * len(self.atoms))
        else:
            self.scatter.set_offsets(np.empty((0, 2)))

        # (Keep the Text Label logic with zorder=100 from the previous step)
        for t in self.texts: t.remove()
        self.texts = []
        for i, (x, y) in enumerate(self.atoms):
            txt = self.ax.text(x, y, str(i + 1), color='#00FF00', fontweight='bold',
                               ha='center', va='center', zorder=100)
            txt.set_path_effects([patheffects.withStroke(linewidth=2, foreground='black')])
            self.texts.append(txt)

        self.fig.canvas.draw_idle()


class AutoAtomDetector:
    def __init__(self, image_data, nm_per_pixel, v1_px, v2_px, img_name="Lattice"):
        # 1. Core Data
        #self.image = np.flipud(np.nan_to_num(image_data, nan=np.nanmin(image_data)))
        self.image = np.nan_to_num(image_data, nan=np.nanmin(image_data))
        self.nm_per_pixel = nm_per_pixel
        self.img_name = img_name
        
        # 2. Lattice Geometry (for Masking)
        self.v1 = np.array(v1_px)*2
        self.v2 = np.array(v2_px)*2
        self.mask = self.generate_lattice_mask()

        # 3. User Settings
        self.atom_radius_nm = 0.08
        self.min_dist_nm = 0.21
        self.atom_alpha = 0.55
        self.enforce_dist = False
        self.threshold_rel = 0.05
        
        self.atoms_raw = []
        self.atoms_filtered = []
        self.texts = []

        # 4. Setup Figure
        self.fig, self.ax = plt.subplots(figsize=(12, 9))
        plt.subplots_adjust(left=0.1, bottom=0.2, right=0.8, top=0.9)
        self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        
        h, w = self.image.shape
        self.nm_extent = [0, w * self.nm_per_pixel, 0, h * self.nm_per_pixel]
        self.ax.imshow(self.image, cmap='afmhot', origin='lower', extent=self.nm_extent)
        self.scatter = self.ax.scatter([], [], color='cyan', edgecolors='white', zorder=50, alpha=self.atom_alpha)

        self.setup_ui()
        self.run_detection()

    def generate_lattice_mask(self):
        """Creates the parallelogram mask based on v1 and v2 vectors."""
        h, w = self.image.shape
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        pix_coords = np.vstack((x_grid.flatten(), y_grid.flatten())).T
        
        # Define parallelogram relative to the crop origin (0,0)
        # Note: If your vectors were absolute, you'd subtract the min_v_offset here
        pts = np.array([[0,0], self.v1, self.v1 + self.v2, self.v2])
        mask = Path(pts).contains_points(pix_coords).reshape(h, w)
        return mask

    def setup_ui(self):
        # UI Placement (aligned to the right side)
        ax_radius = plt.axes([0.83, 0.75, 0.08, 0.04])
        self.txt_radius = TextBox(ax_radius, 'Radius (nm)', initial=str(self.atom_radius_nm))
        self.txt_radius.on_submit(self.update_radius)

        ax_dist = plt.axes([0.83, 0.65, 0.08, 0.04])
        self.txt_dist = TextBox(ax_dist, 'Min Dist (nm)', initial=str(self.min_dist_nm))
        self.txt_dist.on_submit(self.update_min_dist)

        ax_thresh = plt.axes([0.83, 0.55, 0.08, 0.03])
        self.sld_thresh = Slider(ax_thresh, 'Thresh', 0.001, 0.8, valinit=self.threshold_rel)
        self.sld_thresh.on_changed(self.on_slider_change)

        ax_alpha = plt.axes([0.83, 0.45, 0.08, 0.03])
        self.sld_alpha = Slider(ax_alpha, 'Alpha', 0.0, 1.0, valinit=self.atom_alpha)
        self.sld_alpha.on_changed(self.update_alpha)

        ax_check = plt.axes([0.82, 0.35, 0.12, 0.08], frameon=False)
        self.check = CheckButtons(ax_check, ['Strict Spacing'], [self.enforce_dist])
        self.check.on_clicked(self.toggle_enforce)

        ax_save = plt.axes([0.82, 0.15, 0.12, 0.08])
        self.btn_save = Button(ax_save, 'EXPORT CSV', color='#90EE90')
        self.btn_save.on_clicked(self.save_data)

    def run_detection(self):
        raw = peak_local_max(
            self.image, 
            min_distance=3, 
            threshold_rel=self.threshold_rel, 
            labels=self.mask.astype(int)
        )
        self.atoms_raw = raw
        self.apply_enforcement()

    def apply_enforcement(self):
        if self.enforce_dist and len(self.atoms_raw) > 0:
            kept = []
            min_px = self.min_dist_nm / self.nm_per_pixel
            for c in self.atoms_raw:
                if not kept:
                    kept.append(c)
                    continue
                dists = np.linalg.norm(np.array(kept) - c, axis=1)
                if np.all(dists >= min_px):
                    kept.append(c)
            self.atoms_filtered = np.array(kept)
        else:
            self.atoms_filtered = self.atoms_raw
        self.update_plot()

    def update_alpha(self, val):
        self.atom_alpha = val
        self.scatter.set_alpha(val)
        self.fig.canvas.draw_idle()

    def on_slider_change(self, val):
        self.threshold_rel = val
        self.run_detection()

    def update_radius(self, text):
        try: self.atom_radius_nm = float(text); self.update_plot()
        except: pass

    def update_min_dist(self, text):
        try: self.min_dist_nm = float(text); self.apply_enforcement()
        except: pass

    def toggle_enforce(self, label):
        self.enforce_dist = not self.enforce_dist
        self.apply_enforcement()

    def onclick(self, event):
        if event.inaxes != self.ax: return
        
        click_px_x = event.xdata / self.nm_per_pixel
        click_px_y = event.ydata / self.nm_per_pixel
        new_atom_px = np.array([click_px_y, click_px_x])

        # Right Click: Delete
        if event.button == 3:
            if len(self.atoms_filtered) == 0: return
            pts_nm = self.atoms_filtered[:, [1, 0]] * self.nm_per_pixel
            dists = np.linalg.norm(pts_nm - np.array([event.xdata, event.ydata]), axis=1)
            nearest = np.argmin(dists)
            if dists[nearest] < 0.2:
                self.atoms_filtered = np.delete(self.atoms_filtered, nearest, axis=0)
                self.atoms_raw = self.atoms_filtered 
                self.update_plot()

        # Left Click: Add
        elif event.button == 1:
            can_add = True
            if len(self.atoms_filtered) > 0:
                pts_nm = self.atoms_filtered[:, [1, 0]] * self.nm_per_pixel
                dists = np.linalg.norm(pts_nm - np.array([event.xdata, event.ydata]), axis=1)
                if np.any(dists < self.min_dist_nm): can_add = False
            
            if can_add:
                if len(self.atoms_filtered) == 0: self.atoms_filtered = np.array([new_atom_px])
                else: self.atoms_filtered = np.vstack([self.atoms_filtered, new_atom_px])
                self.atoms_raw = self.atoms_filtered
                self.update_plot()

    def update_plot(self):
        if len(self.atoms_filtered) > 0:
            pts = self.atoms_filtered[:, [1, 0]] * self.nm_per_pixel
            self.scatter.set_offsets(pts)
            self.scatter.set_alpha(self.atom_alpha)  

            # Marker size logic based on radius
            ppd = 72./self.fig.dpi
            trans = self.ax.transData.transform
            s_px = np.linalg.norm(trans([1, 0]) - trans([0, 0]))
            pts_per_nm = s_px * ppd
            m_size = (self.atom_radius_nm * 2 * pts_per_nm) ** 2
            self.scatter.set_sizes([m_size] * len(pts))
        else:
            self.scatter.set_offsets(np.empty((0, 2)))

        for t in self.texts: t.remove()
        self.texts = []
        if len(self.atoms_filtered) > 0:
            pts = self.atoms_filtered[:, [1, 0]] * self.nm_per_pixel
            for i, (x, y) in enumerate(pts):
                txt = self.ax.text(x, y, str(i + 1), color='#00FF00', fontweight='bold',
                                   ha='center', va='center', zorder=100)
                txt.set_path_effects([patheffects.withStroke(linewidth=2, foreground='black')])
                self.texts.append(txt)
        
        self.ax.set_title(f"Atoms: {len(self.atoms_filtered)} | Thresh: {self.threshold_rel:.3f}")
        self.fig.canvas.draw_idle()

    def save_data(self, event):
        root = Tk(); root.withdraw(); root.attributes("-topmost", True)
        folder = filedialog.askdirectory(title="Select Save Directory")
        root.destroy()
        if not folder: return
        
        prefix = f"{self.img_name}_AUTO_{time.strftime('%Y%m%d_%H%M%S')}"
        pts_nm = self.atoms_filtered[:, [1, 0]] * self.nm_per_pixel
        df = pd.DataFrame(pts_nm, columns=['x_nm', 'y_nm'])
        df.to_csv(os.path.join(folder, f"{prefix}_atoms.csv"), index=False)
        print(f"Saved to {folder}")
