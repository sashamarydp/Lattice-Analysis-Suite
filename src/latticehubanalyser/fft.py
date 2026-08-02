import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
import tkinter as tk
from tkinter import filedialog, simpledialog

class PhysicalFFTHub:
    def __init__(self, data, total_width_nm):
        self.raw_data = np.nan_to_num(data)
        
        # Calculate scaling based on total width
        self.px_width = self.raw_data.shape[1]
        self.nm_per_px = total_width_nm / self.px_width
        
        self.levelled_data = self.plane_fit(self.raw_data)
        
        # 1. Calculate Physical Dimensions
        height_nm = self.levelled_data.shape[0] * self.nm_per_px
        width_nm = total_width_nm
        
        # 2. Compute FFT and Reciprocal Scaling
        win = np.outer(np.hanning(data.shape[0]), np.hanning(data.shape[1]))
        self.full_fft = np.fft.fftshift(np.fft.fft2(self.levelled_data * win))
        self.mag_spectrum = np.log10(np.abs(self.full_fft) + 1e-9)
        
        # Reciprocal FOV (Nyquist frequency limit)
        q_max_y = 1.0 / (2.0 * self.nm_per_px)
        q_max_x = 1.0 / (2.0 * self.nm_per_px)
        self.fft_extent = [-q_max_x, q_max_x, -q_max_y, q_max_y]

        # 3. Setup Figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(14, 7))
        plt.subplots_adjust(bottom=0.15)
        
        # Real Space Display (nm)
        v_min, v_max = np.percentile(self.levelled_data, [2, 98])
        self.ax1.imshow(self.levelled_data, cmap='afmhot', origin='lower', 
                        extent=[0, width_nm, 0, height_nm], vmin=v_min, vmax=v_max)
        self.ax1.set_title(f"Real Space ({width_nm:.1f}nm width)")
        self.ax1.set_xlabel("nm")

        # FFT Display (nm^-1)
        self.im_fft = self.ax2.imshow(self.mag_spectrum, cmap='magma', origin='lower',
                                      extent=self.fft_extent)
        self.ax2.set_title("Reciprocal Space: Select peak for d-spacing")
        self.ax2.set_xlabel("$nm^{-1}$")
        self.ax2.set_ylabel("$nm^{-1}$")
        
        # Initial zoom into a relevant lattice range (+/- 15 nm^-1)
        self.ax2.set_xlim(-15, 15)
        self.ax2.set_ylim(-15, 15)

        self.rs = RectangleSelector(self.ax2, self.on_fft_select,
                                    useblit=True, button=[1], interactive=True,
                                    props=dict(facecolor='cyan', edgecolor='white', alpha=0.3))
        plt.show()

    def plane_fit(self, data):
        X, Y = np.meshgrid(np.arange(data.shape[1]), np.arange(data.shape[0]))
        coords = np.column_stack([X.ravel(), Y.ravel(), np.ones(data.size)])
        coefs, _, _, _ = np.linalg.lstsq(coords, data.ravel(), rcond=None)
        return data - (coefs[0] * X + coefs[1] * Y + coefs[2])

    def on_fft_select(self, eclick, erelease):
        xs, xe = sorted([eclick.xdata, erelease.xdata])
        ys, ye = sorted([eclick.ydata, erelease.ydata])
        
        # Calculate center of selection in q-space
        q_x, q_y = (xs + xe) / 2.0, (ys + ye) / 2.0
        q_mag = np.sqrt(q_x**2 + q_y**2)
        
        if q_mag > 0:
            d_spacing = 1.0 / q_mag 
            # Update title with spacing in nm and Angstroms
            self.ax2.set_title(f"q: {q_mag:.3f} $nm^{{-1}}$ | d: {d_spacing:.3f} nm ({d_spacing*10:.2f} Å)")
        
        # Contrast adjustment for the FFT
        freq_axis_x = np.linspace(self.fft_extent[0], self.fft_extent[1], self.mag_spectrum.shape[1])
        freq_axis_y = np.linspace(self.fft_extent[2], self.fft_extent[3], self.mag_spectrum.shape[0])
        
        idx_xs, idx_xe = np.searchsorted(freq_axis_x, [xs, xe])
        idx_ys, idx_ye = np.searchsorted(freq_axis_y, [ys, ye])
        
        region = self.mag_spectrum[idx_ys:idx_ye, idx_xs:idx_xe]
        if region.size > 0:
            self.im_fft.set_clim(np.percentile(region, [1, 99]))
            
        self.fig.canvas.draw_idle()

def launch_fft():
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    path = filedialog.askopenfilename(filetypes=[("Numpy Files", "*.npy")])
    if path:
        # Prompt for image width in nm
        total_w = simpledialog.askfloat("Scaling", "Enter Total Image Width (nm):", initialvalue=10.0)
        root.destroy()
        if total_w:
            data = np.load(path)
            PhysicalFFTHub(data, total_w)
    else:
        root.destroy()