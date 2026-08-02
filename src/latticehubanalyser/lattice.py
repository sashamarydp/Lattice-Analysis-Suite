import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button


class DraggableLattice:
    def __init__(self, data, scale,  n_grid=12):
        self.data = data # data is the image in .npy form
        self.scale = scale # nm per pixel
        self.n_grid = n_grid
        self.nm_per_pixel = scale
        self.lattice_results = {}
        self.p0, self.p1, self.p2 = np.array([100.,100.]), np.array([150.,100.]), np.array([100.,150.])
        # self.p0, self.p1, self.p2 set starting pixel coords for origin, lattice vec 1 and lattice vec 2
        
        self.fig, self.ax = plt.subplots(figsize=(8, 8))

        # extent=[left, right, bottom, top] transforms the axes to nanometers
        img_extent = [0, data.shape[1]*scale, 0, data.shape[0]*scale]
        v_min_img, v_max_img = np.percentile(data, [1, 99])
        self.ax.imshow(data, cmap='afmhot', origin='lower', extent=img_extent, vmin=v_min_img,vmax=v_max_img) # displays .npy image data and 'lower' sets bottom-left vertex to origin
        self.ax.set_xlabel('nm')
        self.ax.set_ylabel('nm')

        #  Lock axes to the image size to prevent negative space padding ---
        self.ax.set_xlim(0, data.shape[1])
        self.ax.set_ylim(0, data.shape[0])
        
        # --- STYLE CHANGES ---
        # Dark blue dots ('b'), no transparency (alpha=1.0), thicker markers
        self.points_plot, = self.ax.plot(self.p0[0]*scale, self.p0[1]*scale, 'bo', 
                                        markersize=6, alpha=1.0, picker=True, pickradius=15)
        self.p1_plot, = self.ax.plot(self.p1[0]*scale, self.p1[1]*scale, 'bo', markersize=6, picker=True)
        self.p2_plot, = self.ax.plot(self.p2[0]*scale, self.p2[1]*scale, 'bo', markersize=6, picker=True)
        #  above plots the three points that form the lattice and allows them to be dragged
        
        self.lines = []
        self.update_grid()

        self.selected_point = None
        self.fig.canvas.mpl_connect('pick_event', self.on_pick)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)

        #lattice data storage
        ax_confirm = plt.axes([0.7, 0.02, 0.2, 0.05])
        self.btn_confirm = Button(ax_confirm, 'Save Lattice', color='#ADD8E6')
        self.btn_confirm.on_clicked(self.store_lattice_data)
        
        # Force axis to stay within image bounds
        self.ax.set_xlim(0, data.shape[1]*scale)
        self.ax.set_ylim(0, data.shape[0]*scale)
        plt.show(block=False)

    def update_grid(self): # function that calculates the lattice vectors 
        for line in self.lines: line.remove()
        self.lines = []
        ''
        # Convert pixel vectors to nm vectors
        v1 = (self.p1 - self.p0) * self.scale
        v2 = (self.p2 - self.p0) * self.scale
        origin = self.p0 * self.scale # v1 and v2 are difference in coords between the 2 lattice vec points and origin
        
        # --- STYLE CHANGES: Cyan grid ('c-'), thicker lines (lw=1.0) ---
        for i in range(-self.n_grid, self.n_grid + 1):
            # Lines along v1
            s1 = origin + i*v2 - self.n_grid*v1
            e1 = origin + i*v2 + self.n_grid*v1
            # Lines along v2
            s2 = origin + i*v1 - self.n_grid*v2
            e2 = origin + i*v1 + self.n_grid*v2
            
            self.lines.extend(self.ax.plot([s1[0], e1[0]], [s1[1], e1[1]], 'c-', alpha=0.6, lw=1.0))
            self.lines.extend(self.ax.plot([s2[0], e2[0]], [s2[1], e2[1]], 'c-', alpha=0.6, lw=1.0))

    def on_pick(self, event):
        # Identify which point was clicked based on its data
        if event.artist == self.points_plot: self.selected_point = 0
        elif event.artist == self.p1_plot: self.selected_point = 1
        elif event.artist == self.p2_plot: self.selected_point = 2 # Identify which point was clicked based on its data
    def on_motion(self, event):
        if self.selected_point is not None and event.xdata is not None:
            # Convert nm mouse position back to pixels for internal logic
            new_pos_px = np.array([event.xdata, event.ydata]) / self.scale
            
            if self.selected_point == 0: self.p0 = new_pos_px
            elif self.selected_point == 1: self.p1 = new_pos_px
            elif self.selected_point == 2: self.p2 = new_pos_px
            
            # Update markers in nm
            self.points_plot.set_data([self.p0[0]*self.scale], [self.p0[1]*self.scale])
            self.p1_plot.set_data([self.p1[0]*self.scale], [self.p1[1]*self.scale])
            self.p2_plot.set_data([self.p2[0]*self.scale], [self.p2[1]*self.scale])
            
            self.update_grid()
            self.fig.canvas.draw_idle()
    def on_release(self, event): self.selected_point = None

    def store_lattice_data(self, event, save_path=None):
        import pandas as pd
        # 1. Calculate Vectors
        v1_px = self.p1 - self.p0
        v2_px = self.p2 - self.p0
        v1_nm = v1_px * self.scale
        v2_nm = v2_px * self.scale
        
        if save_path is None:
            # 2. Open Directory Picker
            root = Tk(); root.withdraw(); root.attributes("-topmost", True)
            save_path = filedialog.asksaveasfilename(
                title="Save Lattice Metadata",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv")],
                initialfile="lattice_metadata.csv"
            )
            root.destroy()

            if not save_path:
                print("Save cancelled.")
                return

        # 3. Organize Data for CSV
        # We save pixel and nm values so the reconstruction script has everything it needs
        data = {
            'parameter': ['origin_x_px', 'origin_y_px', 'v1_x_px', 'v1_y_px', 
                          'v2_x_px', 'v2_y_px', 'v1_len_nm', 'v2_len_nm', 'nm_per_pixel'],
            'value': [self.p0[0], self.p0[1], v1_px[0], v1_px[1], 
                      v2_px[0], v2_px[1], np.linalg.norm(v1_nm), np.linalg.norm(v2_nm), self.scale]
        }
        
        # 4. Save using Pandas
        pd.DataFrame(data).to_csv(save_path, index=False)
        
        # Keep internal reference for current session
        self.lattice_results = data 
        print(f"Lattice metadata successfully saved to: {save_path}")
        
def generate_lattice_report_with_ref(tool):
    # 1. Calculate your measured vectors
    v1 = (tool.p1 - tool.p0) * tool.scale
    v2 = (tool.p2 - tool.p0) * tool.scale
    
    # 2. Magnitudes and Angles
    len_a = np.linalg.norm(v1)
    len_b = np.linalg.norm(v2)
    alpha = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (len_a * len_b), -1.0, 1.0)))
    theta = np.degrees(np.arctan2(v1[1], v1[0]))

    # 3. Define Ag(111) Reference Vectors
    ag_a_len = 0.2889 # nm
    ag_tilt = np.radians(-12)
    ag_internal = np.radians(60)
    
    ag_v1 = np.array([ag_a_len * np.cos(ag_tilt), ag_a_len * np.sin(ag_tilt)])
    ag_v2 = np.array([ag_a_len * np.cos(ag_tilt + ag_internal), 
                      ag_a_len * np.sin(ag_tilt + ag_internal)])

    # --- VISUALIZATION ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot Measured Vectors (Thick lines)
    ax1.plot([0, v1[0]], [0, v1[1]], 'b-o', lw=2.5, label=f'Measured a ({len_a:.2f}nm)')
    ax1.plot([0, v2[0]], [0, v2[1]], 'r-o', lw=2.5, label=f'Measured b ({len_b:.2f}nm)')
    
    # Plot Ag(111) Reference (Dashed lines)
    ax1.plot([0, ag_v1[0]], [0, ag_v1[1]], 'k--', lw=1.5, label='Ag(111) ref a')
    ax1.plot([0, ag_v2[0]], [0, ag_v2[1]], 'k:', lw=1.5, label='Ag(111) ref b')
    
    # Add a horizontal reference line
    ax1.axhline(0, color='gray', lw=0.8, ls='-', alpha=0.3)

    # FIXING THE BOX: Force the plot to contain all vectors
    # We collect all x and y points to calculate the required range
    all_pts = np.array([[0,0], v1, v2, ag_v1, ag_v2])
    x_max, x_min = all_pts[:,0].max(), all_pts[:,0].min()
    y_max, y_min = all_pts[:,1].max(), all_pts[:,1].min()
    
    pad = 0.15 * max(len_a, len_b)
    ax1.set_xlim(x_min - pad, x_max + pad)
    ax1.set_ylim(y_min - pad, y_max + pad)
    
    ax1.set_aspect('equal')
    ax1.set_title("Lattice vs. Ag(111) Reference")
    ax1.set_xlabel("nm")
    ax1.set_ylabel("nm")
    ax1.legend(fontsize='x-small', loc='best')
    ax1.grid(True, alpha=0.1)


    ang_diff = -12-theta
    metrics = [len_a, len_b, alpha, theta, ang_diff]
    # Text Analysis Box
    ax2.axis('off')
    stats_text = (
        f"LATTICE ANALYSIS\n"
        f"{'-'*25}\n"
        f"MEASURED:\n"
        f"|a|: {metrics[0]:.4f} nm\n"
        f"|b|: {metrics[1]:.4f} nm\n"
        f"α:   {metrics[2]:.2f}°\n"
        f"θ:   {metrics[3]:.2f}° (Measured)\n\n"
        f"REFERENCE (Ag111):\n"
        f"|a|: {ag_a_len:.4f} nm\n"
        f"θ:   -12.00° (Fixed)\n"
        f"{'-'*25}\n"
        f"THETA DIFFERENCE:\n"
        f"{metrics[4]:.2f}°"
    )
    ax2.text(0.05, 0.5, stats_text, fontsize=11, family='monospace', va='center')

    plt.tight_layout()
    plt.show()
    
    return metrics

