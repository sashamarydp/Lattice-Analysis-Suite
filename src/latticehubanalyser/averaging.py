import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.widgets import Button
from matplotlib.path import Path

class InfiniteLatticeAuditor:
    def __init__(self, tool_obj):
        # 1. Surgical Memory Fix: Close previous instance
        if hasattr(self, 'fig') and self.fig is not None:
            plt.close(self.fig)
        
        self.data = tool_obj.data
        self.scale = tool_obj.scale
        self.p0, self.p1, self.p2 = tool_obj.p0, tool_obj.p1, tool_obj.p2
        self.v1, self.v2 = self.p1 - self.p0, self.p2 - self.p0

        self.nm_per_pixel = tool_obj.nm_per_pixel
        
        self.selected_ids = set()
        self.cells = []
        self.recon = None
        
        v_min_img, v_max_img = np.percentile(self.data, [1, 99])

        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        plt.subplots_adjust(bottom=0.2)
        self.extent = [0, self.data.shape[1]*self.scale, 0, self.data.shape[0]*self.scale]
        self.ax.imshow(self.data, cmap='afmhot', origin='lower', extent=self.extent, vmin=v_min_img,vmax=v_max_img)
        self.ax.set_xlabel("nm")
        self.ax.set_ylabel("nm")
        
        self.generate_grid()
        
        # Add these lines inside __init__
        self.ax_btn = plt.axes([0.15, 0.05, 0.3, 0.07]) # average button
        self.btn = Button(self.ax_btn, 'AVERAGE & TILE', color='#00FFFF')
        self.btn.on_clicked(self.execute_average)
        
        self.ax_exp = plt.axes([0.6, 0.05, 0.3, 0.07]) # export button
        self.btn_exp = Button(self.ax_exp, 'SAVE .NPY AND .JPG', color='#90EE90')
        self.btn_exp.on_clicked(self.export_results)

        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.ax.set_title("Select cells, then press AVERAGE")
        plt.show(block=False)

    def generate_grid(self):
        idx = 0
        for i in range(-45, 45):
            for j in range(-45, 45):
                c0 = self.p0 + i*self.v1 + j*self.v2
                mid = c0 + (self.v1 + self.v2)/2
                # Ensure grid stays within a reasonable margin of the data
                if -10 < mid[0] < self.data.shape[1]+10 and -10 < mid[1] < self.data.shape[0]+10:
                    pts_nm = np.array([c0, c0+self.v1, c0+self.v1+self.v2, c0+self.v2]) * self.scale
                    poly = Polygon(pts_nm, closed=True, fill=True, fc='red', alpha=0.18, 
                                   ec='#39FF14', lw=1.5, zorder=10)
                    self.ax.add_patch(poly)
                    self.cells.append({'id': idx, 'poly': poly, 'coords': (c0, self.v1, self.v2), 'mid_nm': mid*self.scale})
                    idx += 1

    def on_click(self, event):
        """Handles click event"""
        if event.inaxes != self.ax: return
        click_nm = np.array([event.xdata, event.ydata]) #coordinates of click
        dists = [np.linalg.norm(click_nm - c['mid_nm']) for c in self.cells] #llist of distances from click to cells 
        if not dists: return #if 
        closest_idx = np.argmin(dists) #index of distance from click to nearest cell
        if dists[closest_idx] < (np.linalg.norm(self.v1*self.scale)*0.8): #if distance within threshold of 80% of minimum distance of scaled bravais vector
            cell = self.cells[closest_idx] # identifies closest cell
            if cell['id'] in self.selected_ids: #removes cell if already selected
                self.selected_ids.remove(cell['id'])
                cell['poly'].set_facecolor('red'); cell['poly'].set_alpha(0.05)
            else:
                self.selected_ids.add(cell['id']) #adds cell if not selected 
                cell['poly'].set_facecolor('cyan'); cell['poly'].set_alpha(0.4)
            self.fig.canvas.draw_idle()

    def execute_average(self, event):
        """Creates the averaged cell. NaN-Median type of averaging"""
        if not self.selected_ids: return #essentially do nothing if nothing is selected
        
        all_vecs = np.array([[0,0], self.v1, self.v2, self.v1+self.v2])  #array of parallelogram vertices (from bravais vecs)
        min_v = np.floor(np.min(all_vecs, axis=0)).astype(int) #np.min(all_vecs, axis=0) finds lowers x,y vlues across the 4 vertices in all_vects
        max_v = np.ceil(np.max(all_vecs, axis=0)).astype(int)
        # above two lines find smallest and largest integer coordinates that encompass parallelogram unit cell
    
        h, w = max_v[1] - min_v[1], max_v[0] - min_v[0] #determines size of rectangle crop needed to fit parallelogram within
        
        y_grid, x_grid = np.mgrid[0:h, 0:w] #2D array of row and column indices
        points = np.vstack((x_grid.flatten(), y_grid.flatten())).T # flattens the grid into pair list [[0,0], [1,0], [2,0]...]
        # we use points to test if inside or out of parallelogram

        # GEOMETRIC MASK
        rel_path = Path(all_vecs[[0, 1, 3, 2, 0]] - min_v) # all_vecs[[0, 1, 3, 2, 0]] re-orders your vertices (0, v1, v1+v2, v2, 0) to draw a continuous closed loop. -min_v shifts global coordinates into local relative to top-left of crop
        mask = rel_path.contains_points(points).reshape(h, w) # Checks every pixel in points, returns True if inside parallelogram, False otherwise. The .reshape turns boolean list into 2D image-shaped mask
        
        masked_stack = []
        full_stack = []

        for idx in self.selected_ids: # go through selected cells
            c0 = self.cells[idx]['coords'][0].astype(int) #get anchor point of selected cell (current one in the for loop)
            y_start, y_end = c0[1] + min_v[1], c0[1] + max_v[1]
            x_start, x_end = c0[0] + min_v[0], c0[0] + max_v[0]
            #above defines crop window by adding bravais lattice vectors to anchor point
            #should fit parallelogram inside
            
            if (y_start >= 0 and y_end <= self.data.shape[0] and  # boundary protection against windows that sit outside of image
                x_start >= 0 and x_end <= self.data.shape[1]):
                crop = self.data[y_start:y_end, x_start:x_end] #slices pixels out of the image
                if crop.shape == (h, w): # adds cell to stack only if all pixes respect size
                    masked_stack.append(np.where(mask, crop, np.nan)) # if pixel inside, mask is True and keeps pixel from crop, if pixel is outside, replaces data with np.nan
                    full_stack.append(crop)

        if not full_stack: return

        # Calculate and detach from stack (NaN Median Averaging)
        raw_result_masked = np.nanmedian(masked_stack, axis=0).copy() # .copy() to ensure data is moved to a new address in memory
        
        #DEBUGGER TO FIND MAX INTENSITY
        #valid_max = np.nanmax(raw_result_masked)
        #print(f"DEBUG: Actual data found! Max intensity is: {valid_max:.2e}")

        # Assigning to class  
        self.final_parallelogram = raw_result_masked
        self.full_avg = np.median(full_stack, axis=0).copy()

        # replace NaNs with 0.0, but we no normalization yet
        # keeps the atomic signal exactly as in self.final_parallelogram
        #global final_fp
        #final_fp = np.nan_to_num(raw_result_masked, nan=0.0).copy()
        #debug printer
        #print(final_fp)
        
        self.min_v_offset = min_v
        
        # Result Plot with Nanometer extent
        fig_res, ax_res = plt.subplots()
        res_extent = [0, w*self.scale, 0, h*self.scale]

        #plot the RAW data (with NaNs), matplotlib handles NaNs 
        # by making them transparent, showing the true averaged cell clearly.
        im = ax_res.imshow(self.final_parallelogram, cmap='afmhot', origin='lower', extent=res_extent)

        # Add a colorbar to verify the intensity values are not zero
        plt.colorbar(im, ax=ax_res, label='Intensity (a.u.)')
        
        #Display averaged data
        ax_res.set_title(f"Averaged Unit Cell")
        ax_res.set_xlabel("nm")
        ax_res.set_ylabel("nm")
        fig_res.canvas.draw()
        
        # Start high-precision reconstruction
        self.infinite_reconstruction(self.full_avg, min_v)

        # Tiled reconstruction (big image)
        #self.infinite_reconstruction(self.final_parallelogram, min_v)
        plt.show()
        
    def export_results(self, event, selected_path=None):
        """Saves .npy, raw .jpg, and full .png plots with axes to a selected folder."""
        import os
        import numpy as np
        import matplotlib.pyplot as plt
        from tkinter import filedialog, Tk

        if selected_path is None:
            # 1. Open Directory Selector
            root = Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            selected_path = filedialog.askdirectory(title="Select Folder to Save Lattice Results")
            root.destroy()

            if not selected_path:
                print("Export cancelled.")
                return

        # 2. Define targets
        h_cell, w_cell = self.final_parallelogram.shape
        cell_extent = [0, w_cell*self.scale, 0, h_cell*self.scale]
        
        save_targets = [
            (self.final_parallelogram, "unit_cell", cell_extent, "Averaged Unit Cell"),
            (self.recon, "seamless_reconstruction", self.extent, "Seamless Reconstruction")
        ]
        
        

        for data_source, filename, extent, title in save_targets:
            if data_source is None: 
                continue
            
            # --- CRITICAL FIX: Explicit Copy & NaN handling ---
            # We create a clean, independent numeric array
            if filename == "seamless_reconstruction":
                clean_data = np.nan_to_num(data_source, nan=0.0, copy=True)
            else:
                clean_data = self.final_parallelogram.copy()
            
            # Diagnostic check to catch the 'zero' bug in the console
            max_val = np.max(clean_data)
            if max_val == 0:
                print(f"Warning: {filename} contains only zeros at export time.")
            
            # Generate unique base path
            base_path = os.path.join(selected_path, filename)
            counter = 1
            while os.path.exists(f"{base_path}.npy"):
                base_path = os.path.join(selected_path, f"{filename}({counter})")
                counter += 1

            # A) SAVE RAW DATA (.npy)
            np.save(f"{base_path}.npy", clean_data)
            
            # B) SAVE RAW IMAGE (.jpg) - No axes
            # Only calculate percentiles on pixels that are part of the structure (>0)
            valid_pixels = clean_data[clean_data > 0]
            if valid_pixels.size > 0:
                v_min, v_max = np.percentile(valid_pixels, [1, 99])
            else:
                v_min, v_max = 0, 1
            
            plt.imsave(f"{base_path}.jpg", clean_data, cmap='afmhot', 
                       origin='lower', vmin=v_min, vmax=v_max)

            # C) SAVE FULL PLOT (.png) - With axes and labels
            fig_exp, ax_exp = plt.subplots(figsize=(8, 7))
            im = ax_exp.imshow(clean_data, cmap='afmhot', origin='lower', 
                               extent=extent, vmin=v_min, vmax=v_max)
            
            ax_exp.set_title(title)
            ax_exp.set_xlabel("nm")
            ax_exp.set_ylabel("nm")
            plt.colorbar(im, ax=ax_exp, label="Intensity (a.u.)")
            
            fig_exp.savefig(f"{base_path}_plot.png", dpi=300, bbox_inches='tight')
            plt.close(fig_exp) 

            print(f"Exported triplet for {filename} to: {selected_path} (Max Intensity: {max_val:.2e})")

    def infinite_reconstruction(self, avg, min_v):
        """High-precision reconstruction using Bilinear Interpolation with NaN protection."""
        from scipy.ndimage import map_coordinates

        # 1. CLEAN THE DATA: Replace NaNs with 0.0 before interpolation
        # This prevents the 'White Grid' holes and NaN-blurring
        #avg_clean = np.nan_to_num(avg, nan=0.0) #deprecated

        # 2. Matrices setup
        M = np.array([self.v1, self.v2]).T 
        M_inv = np.linalg.inv(M)
        
        h, w = self.data.shape
        yy, xx = np.indices((h, w)) 
        coords = np.stack((xx.ravel() - self.p0[0], yy.ravel() - self.p0[1]), axis=1)
        
        # 3. Transform and wrap
        uv = coords @ M_inv.T 
        uv_frac = uv % 1.0 
        
        # 4. Map to local space (keep as float for bilinear)
        local_coords = uv_frac @ M.T - min_v 
        
        # 5. Sampling (Using row/col order [[y], [x]]) bilinear
        # map_coordinates expects [[y_coords], [x_coords]]
        sample_coords = np.vstack([local_coords[:, 1], local_coords[:, 0]])
        
        recon_flat = map_coordinates(
            avg,  #using unmasked full_avg instead of avg_clean // no longer needed
            sample_coords, 
            order=1,          # 1 = Bilinear (Smooth), 0 = Nearest (Jagged)
            mode='reflect' # Mirror edge pixels for ultra-seamless boundary
        )
        
        self.recon = recon_flat.reshape((h, w))
        
        # 6. Visualization (Force contrast for 10^-11 values)
        fig_tile, ax_tile = plt.subplots(figsize=(8, 8))
        
        # Robust scaling ignores extreme noise and handles small numbers
        v_min, v_max = np.percentile(self.recon, [1, 99])
        
        ax_tile.imshow(
            self.recon, 
            cmap='afmhot', 
            origin='lower', 
            extent=self.extent,
            vmin=v_min, 
            vmax=v_max
        )
        
        ax_tile.set_title("Seamless Reconstruction (Bilinear & Cleaned)")
        ax_tile.set_xlabel("nm")
        ax_tile.set_ylabel("nm")
        fig_tile.canvas.draw()