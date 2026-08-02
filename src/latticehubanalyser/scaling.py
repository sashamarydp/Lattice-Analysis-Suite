import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox
from tkinter import filedialog, Tk
import os

class ImageScaleManager:
    def __init__(self, file_path):
        # 1. Load Data
        try:
            image = np.load(file_path)
            self.image = np.flipud(image)
            self.filename = os.path.basename(file_path)
        except Exception as e:
            print(f"Error loading file: {e}")
            return

        self.h, self.w = self.image.shape
        self.image_size_nm = 15.0
        self.nm_per_pixel = self.image_size_nm / self.w
        
        # 2. Setup Figure
        self.fig, self.ax = plt.subplots(figsize=(9, 7))
        plt.subplots_adjust(left=0.1, bottom=0.15, right=0.7, top=0.9)

        v_min_img, v_max_img = np.percentile(self.image, [1, 99])
        
        # Initialize Image with extent
        self.im_display = self.ax.imshow(
            self.image, cmap='afmhot', origin='lower',
            extent=[0, self.image_size_nm, 0, (self.h/self.w)*self.image_size_nm],
            vmin=v_min_img, vmax=v_max_img
        )
        
        self.ax.set_title(f"Scaling: {self.filename}")
        self.ax.set_xlabel("nm")
        self.ax.set_ylabel("nm")

        #self.ax.set_xlabel("Nanometers (nm)")
        #self.ax.set_ylabel("Nanometers (nm)")

        # 3. Create TextBox in the 'Sidebar'
        ax_nm_size = plt.axes([0.78, 0.6, 0.12, 0.04]) 
        self.txt_size = TextBox(
            ax_nm_size, 
            'Width (nm)', # The label text
            initial=str(self.image_size_nm)
        )
        
        # --- REPOSITION LABEL TO TOP ---
        # (0.5 is centered horizontally, 1.5 is comfortably above the box)
        self.txt_size.label.set_position((0.5, 1.5)) 
        self.txt_size.label.set_horizontalalignment('center')
        self.txt_size.label.set_weight('bold')
        self.txt_size.label.set_size(10)
        
        self.txt_size.on_submit(self.update_size)
        
        plt.show(block=False)

    def update_size(self, text):
        try:
            val = float(text)
            if val <= 0: raise ValueError
            
            self.image_size_nm = val
            self.nm_per_pixel = self.image_size_nm / self.w
            
            # Update the plot coordinates in real-time
            self.update_plot()
            print(f"New Scale: {self.nm_per_pixel:.6f} nm/px")
            
        except ValueError:
            print("Invalid input: Enter a positive number.")

    def update_plot(self):
        # Update the visual extent of the image
        new_w = self.image_size_nm
        new_h = (self.h / self.w) * new_w
        self.im_display.set_extent([0, new_w, 0, new_h])
        
        # Adjust axes limits to match new extent
        self.ax.set_xlim(0, new_w)
        self.ax.set_ylim(0, new_h)
        
        self.fig.canvas.draw_idle()