import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from tkinter import filedialog, Tk, simpledialog, messagebox, Listbox, Button, SINGLE, Label
from scipy.optimize import linear_sum_assignment

def get_coords(df):
    patterns = [(['frac_x', 'frac_y']), (['u', 'v']), (['x_frac', 'y_frac']), (['x_nm', 'y_nm'])]
    for cols in patterns:
        if all(c in df.columns for c in cols):
            return df[cols].values, cols
    raise KeyError("Coordinate columns not found.")

def select_master_file(file_list):
    """Creates a standalone popup to choose the reference file."""
    select_window = Tk()
    select_window.title("Reference Selection")
    select_window.attributes("-topmost", True)
    
    Label(select_window, text="Step 1: Choose your Master Reference File", font=('Arial', 10, 'bold')).pack(pady=10)

    listbox = Listbox(select_window, selectmode=SINGLE, width=70, height=10)
    for f in file_list:
        listbox.insert("end", os.path.basename(f))
    listbox.pack(padx=20, pady=10)

    selection = {"index": None}

    def on_select():
        if listbox.curselection():
            selection["index"] = listbox.curselection()[0]
            select_window.quit() 

    Button(select_window, text="Confirm Master Selection", command=on_select, bg='#90EE90').pack(pady=10)
    
    select_window.mainloop()
    idx = selection["index"]
    select_window.destroy() 
    return idx

def align_and_compare_refined():
    # Setup the main hidden root for dialogs
    root = Tk()
    root.withdraw()
    
    # 1. Select Files
    files_tuple = filedialog.askopenfilenames(title="Select 2+ Fractional CSVs", filetypes=[("CSV Files", "*.csv")])
    if not files_tuple or len(files_tuple) < 2:
        root.destroy()
        return
    files = list(files_tuple)

    # 2. Pick the Master
    master_idx = select_master_file(files)
    if master_idx is None:
        root.destroy()
        return
        
    master_path = files.pop(master_idx)
    master_name = os.path.basename(master_path)

    # 3. Physical Inputs
    root.deiconify() 
    root.attributes("-topmost", True)
    root.withdraw()

    lat_nm = simpledialog.askfloat("Lattice Input", "Lattice Vector Length (nm):", initialvalue=0.25, parent=root)
    drift_nm = simpledialog.askfloat("Threshold Input", "Max allowed drift distance (nm):", initialvalue=0.05, parent=root)
    
    if lat_nm is None or drift_nm is None:
        root.destroy()
        return

    # --- CALCULATION LOGIC ---
    frac_thresh = drift_nm / lat_nm
    master_pts, col_names = get_coords(pd.read_csv(master_path))
    num_master = len(master_pts)
    
    all_data = {f"{master_name}_x": master_pts[:, 0], f"{master_name}_y": master_pts[:, 1]}
    stats_log = []

    for f_path in files:
        fname = os.path.basename(f_path)
        curr_pts, _ = get_coords(pd.read_csv(f_path))
        
        # Periodic Cost Matrix
        cost_matrix = np.zeros((num_master, len(curr_pts)))
        for m_idx in range(num_master):
            for c_idx in range(len(curr_pts)):
                diff = master_pts[m_idx] - curr_pts[c_idx]
                diff = diff - np.round(diff) 
                cost_matrix[m_idx, c_idx] = np.linalg.norm(diff)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        rx, ry, sq_err = np.full(num_master, np.nan), np.full(num_master, np.nan), []

        for m_idx, c_idx in zip(row_ind, col_ind):
            if cost_matrix[m_idx, c_idx] <= frac_thresh:
                rx[m_idx], ry[m_idx] = curr_pts[c_idx]
                sq_err.append(cost_matrix[m_idx, c_idx]**2)

        rmsd_nm = np.sqrt(np.mean(sq_err)) * lat_nm if sq_err else np.nan
        
        # Clean naming for the exported Excel table
        stats_log.append({'Compared_File': fname, 'Master_File': master_name, 'RMSD_nm': rmsd_nm})
        all_data[f"{fname}_x"], all_data[f"{fname}_y"] = rx, ry

    final_df = pd.DataFrame(all_data)
    stats_df = pd.DataFrame(stats_log)

    # --- EXCEL EXPORT PROMPT ---
    if messagebox.askyesno("Export RMSD", "Do you want to save the RMSD results to an Excel file?"):
        save_path = filedialog.asksaveasfilename(
            title="Save RMSD Results",
            defaultextension=".xlsx",
            filetypes=[("Excel Files", "*.xlsx")],
            initialfile="RMSD_Analysis.xlsx"
        )
        if save_path:
            try:
                stats_df.to_excel(save_path, index=False)
                messagebox.showinfo("Success", f"RMSD results saved to:\n{save_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save Excel file:\n{e}")

    # --- PLOTTING ---
    fig = plt.figure(figsize=(18, 7))
    fig.suptitle(f"Atomic Correspondence Analysis (Ref: {master_name})", fontsize=14, fontweight='bold')
    gs = fig.add_gridspec(1, 3)

    # Plot 1: Quantitative Bar Chart
    ax1 = fig.add_subplot(gs[0, 0])
    indices = np.arange(len(stats_df))
    ax1.bar(indices, stats_df['RMSD_nm'], color='#3498db', edgecolor='black')
    ax1.set_xticks(indices)
    ax1.set_xticklabels(stats_df['Compared_File'], rotation=45, ha='right')
    ax1.set_ylabel("Root Mean Square Deviation (nm)")
    ax1.set_title("Deviation from Master Dataset", fontweight='bold')

    # Plot 2: Qualitative Cloud
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(master_pts[:,0], master_pts[:,1], color='black', s=50, marker='x', label='MASTER', zorder=10)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(files)))
    for i, f_path in enumerate(files):
        name = os.path.basename(f_path)
        ax2.scatter(final_df[f"{name}_x"], final_df[f"{name}_y"], color=colors[i], s=25, alpha=0.5, label=name)

    ax2.set_xlim(-0.05, 1.05); ax2.set_ylim(-0.05, 1.05)
    ax2.set_aspect('equal')
    ax2.set_xlabel(r"Fractional $u$ (along $\mathbf{a}$)", fontsize='small')
    ax2.set_ylabel(r"Fractional $v$ (along $\mathbf{b}$)", fontsize='small')
    ax2.set_title("Atomic Sites", fontweight='bold')
    ax2.legend(bbox_to_anchor=(0.5, -0.1), loc='upper center', ncol=1, fontsize='x-small')

    # Plot 3: Averaged Basis
    ax3 = fig.add_subplot(gs[0, 2])
    x_cols = [c for c in final_df.columns if c.endswith('_x')]
    y_cols = [c for c in final_df.columns if c.endswith('_y')]
    mean_x, mean_y = final_df[x_cols].mean(axis=1), final_df[y_cols].mean(axis=1)
    
    ax3.scatter(mean_x, mean_y, color='#e74c3c', s=40, edgecolors='black', label='Basis')
    ax3.set_xlim(-0.05, 1.05); ax3.set_ylim(-0.05, 1.05)
    ax3.set_aspect('equal')
    ax3.set_xlabel(r"Fractional $u$ (along $\mathbf{a}$)", fontsize='small')
    ax3.set_ylabel(r"Fractional $v$ (along $\mathbf{b}$)", fontsize='small')
    ax3.set_title("Refined Atomic Basis", fontweight='bold')

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.show() # Safe to show now that the save prompt happened first
    root.destroy()

if __name__ == "__main__":
    align_and_compare_refined()