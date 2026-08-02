import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox
from tkinter import filedialog, Tk
import os

def load_and_plot_npy():
    # 1. Setup the starting directory
    initial_dir = r"C:\Users\sasha\Desktop\THESIS\Programs\Averaged Unit Cell"
    
    # 2. Open file picker
    root = Tk()
    root.withdraw()  # Hide the main tkinter window
    root.attributes("-topmost", True) # Bring picker to front
    
    file_path = filedialog.askopenfilename(
        initialdir=initial_dir,
        title="Select an Averaged Unit Cell (.npy)",
        filetypes=[("Numpy files", "*.npy")]
    )
    root.destroy()

    if not file_path:
        print("No file selected.")
        return

    # 3. Load the data
    try:
        data = np.load(file_path)
        data = np.flipud(data)
        print(f"Successfully loaded: {os.path.basename(file_path)}")
        print(f"Shape: {data.shape}")
        print(f"Max Value: {np.max(data):.2e}")
        
        v_min, v_max = np.percentile(data, [1, 99])

        # 4. Visualize
        plt.figure(figsize=(6, 6))
        plt.title(f"Preview: {os.path.basename(file_path)}")
        img = plt.imshow(data, cmap='afmhot', origin='lower', vmin=v_min, vmax=v_max)
        plt.colorbar(img, label='Intensity (a.u.)')
        plt.xlabel("Pixels (X)")
        plt.ylabel("Pixels (Y)")
        plt.show()
        
    except Exception as e:
        print(f"Error loading file: {e}")


def select_file():
    """Handles the file picking logic only."""
    initial_dir = r"C:\Users\sasha\Desktop\THESIS\Programs\Averaged Unit Cell"
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        initialdir=initial_dir,
        title="Select an Averaged Unit Cell (.npy)",
        filetypes=[("Numpy files", "*.npy")]
    )
    root.destroy()
    return file_path


def save_project_bundle():
    """Saves all relevant notebook data to a single directory for the Hub to import."""

    # 1. Setup Folder via Picker
    root = Tk(); root.withdraw(); root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title="Select/Create Project Folder")
    print(folder)
    root.destroy()
    if not folder: return None

    try:
        # 2. Save Images (.npy)
        # We use manager.image (original) and auditor.final_parallelogram (averaged)
        #auditor.sav
        np.save(os.path.join(folder, "original_image.npy"), manager.image)
        #np.save(os.path.join(folder, "averaged_cell.npy"), auditor.final_parallelogram)
        if 'lattice_tool' in globals():
            lattice_tool.store_lattice_data(folder)
        if 'auditor' in globals():
            auditor.export_results(folder)

        
        # 3. Save Atom Data (.csv)
        # Priority: manual picker -> auto detector
        if 'picker' in globals() and len(picker.atoms) > 0:
            # Manual Picker stores directly in nm [x, y]
            final_atoms = pd.DataFrame(picker.atoms, columns=['x_nm', 'y_nm'])
            final_atoms['source'] = 'Manual'
        elif 'detector' in globals() and len(detector.atoms_filtered) > 0:
            # Automatic Detector stores in atoms_filtered [y, x]
            pts_nm = detector.atoms_filtered[:, [1, 0]] * detector.nm_per_pixel
            final_atoms = pd.DataFrame(pts_nm, columns=['x_nm', 'y_nm'])
            final_atoms['source'] = 'Automatic'
        else:
            print("No atom positions found to save.")
            final_atoms = pd.DataFrame(columns=['x_nm', 'y_nm', 'source'])
        
        final_atoms.to_csv(os.path.join(folder, "atom_positions.csv"), index=False)

        # 4. Save Lattice Metadata (.csv)
        # Extracted from lattice_tool (DraggableLattice)
        v1_px = lattice_tool.p1 - lattice_tool.p0
        v2_px = lattice_tool.p2 - lattice_tool.p0
        # Inside save_project_bundle()
        # P0 is the global pixel coordinate of the origin
        p0 = lattice_tool.p0 

        # 2. The Crop Corner from the Auditor
        # This is min_v (e.g., [-10, -5])
        crop_offset_px = auditor.min_v_offset 
        
        # 3. The Anchor (Where P0 sits INSIDE the averaged_cell.npy)
        # If P0 is 0,0 and crop starts at -10,-5, the anchor is at +10, +5
        anchor_px = p0 - (p0 + crop_offset_px) # Simplified: -crop_offset_px
        anchor_px = -crop_offset_px 

        meta = {
            'parameter': [
                'origin_x_px', 'origin_y_px', 
                'v1_x_px', 'v1_y_px', 
                'v2_x_px', 'v2_y_px', 
                'anchor_x_px', 'anchor_y_px', # THIS IS THE KEY FOR ALIGNMENT
                'nm_per_pixel'
            ],
            'value': [
                p0[0], p0[1], 
                lattice_tool.p1[0]-p0[0], lattice_tool.p1[1]-p0[1], 
                lattice_tool.p2[0]-p0[0], lattice_tool.p2[1]-p0[1], 
                anchor_px[0], anchor_px[1], 
                manager.nm_per_pixel
            ]
        }

        pd.DataFrame(meta).to_csv(os.path.join(folder, "lattice_metadata.csv"), index=False)

        # 5. Create a State Log (Thesis Method Support)
        with open(os.path.join(folder, "project_log.txt"), "w") as f:
            f.write(f"Project Bundle: {os.path.basename(folder)}\n")
            f.write(f"Export Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Original File: {getattr(manager, 'filename', 'Unknown')}\n")
            f.write(f"Scale: {manager.nm_per_pixel:.6f} nm/pixel\n")
            f.write(f"Atoms Count: {len(final_atoms)}\n")

        print(f"Project Bundle Successfully Saved to: {folder}")
        return folder
    except Exception as e:
        print(f"Error saving bundle: {e}")
        return None