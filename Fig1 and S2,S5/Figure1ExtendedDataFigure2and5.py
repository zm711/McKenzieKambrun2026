# -*- coding: utf-8 -*-
"""
This is for analysis of data related to Figure 1 and its
associated supplemental figures as well as supplemental figure
5
"""

import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import colorsys
import random

# most of the code for reading the csv files and actually processing
# of the data is actually in a pip installable set of files in this folder.
# the code is open-source, so it can be read to understand the functions ocurring
# here. But in general the calculations are done in fiberanalysis_new with plotting
# wrapped in the FiberPlotter class. 

# For supp data I have reorganized the data for ease of use within a dataframe
# csv, but during the analysis it is organized as a set of individual csv files with
# one file per dataset. Also for file naming complex = pericentral. We changed the name
# so any mention of complex is equivalent of pericentral.
import fiberanalysis as fa

# code for Figure 1 is all in the fiberanalysis code included
# raw images/reconstructions were done in Imaris software
fplotter = fa.FiberPlotter(root_path = r'path to files')
fplotter.analyze_all_fibers(5,10,10,1000,1000,1000,True)
# reminder complex=pericentral but old name because files originally had that naming
fplotter.define_types(fiber_types = ['complex', 'midline', 'basket','simple']) 
# Figure 1n,o,p,q,r,s,t,u,
fplotter.plot_lineplot(colors  = ["#3685B9", "#E1A33D", "#2AAB8B", "#CA7AA4"])
# Extended Data Figure 2g
fplotter.plot_corrs()


# %% load csv files with keys of dict being the named files

# "heatmap" in title of appropriate files
folder = Path(r"insert path here")
files = [file for file in folder.glob("*") if "heatmap" in file.name]


def load_dfs(file_paths):

    data_dict = {}
    for file in file_paths:
        name = file.stem.split("_")[3]
        # name = name[:-1]

        df = pd.read_csv(file)
        data_dict[name] = df
    return data_dict


data = load_dfs(files)



# %% helper function to choose easier to read colorblind friendly colors
def _pick_color(name, count):
    # random_value = random.uniform(0.5, 1.5)
    name = name.lower()[:-1]
    if name == "simple":
        cmap = ["#A86400", "#C97A00", "#E28F00", "#F2A51A", "#F5B83D", "#F8C85F"]

    elif name == "basket":
        cmap = ["#006B55", "#18B98E", "#5FD5B0", "#00856A", "#00A37E", "#3AC99F"]
    elif name == "complex":
        cmap = [
            "#8F3A73",
            "#D875AA",
            "#A94B87",
            "#C05B9A",
        ]
    else:
        cmap = ["#0055BC", "#006AA8", "#007FC3", "#1594D0"]
    return cmap[count]


# the colors from Figure 1
colors = ["#3685B9", "#E1A33D", "#2AAB8B", "#CA7AA4"]
# %% plot 3d plots of the fiber types
# Extended Data Figure 2i
def plot_3d(data, good_guys, medoid=False):
    """
    data: pd.DataFrame
        a dataframe with rostral, lateral, and depth information
    good_guys: list
        a list of the fiber subtype to be included in the figure
    medoid: bool
        whether to plot just a medoid point (True) or to plot all points (False)"""
    fig = plt.figure(figsize=(8, 6), facecolor="white", dpi=300)
    ax = fig.add_subplot(111, projection="3d", facecolor="white")
    fiber_count = {"simple": 0, "basket": 0, "complex": 0, "midline": 0}
    for name, df in data.items():
        if name.lower()[:-1] not in good_guys:
            continue
        fiber_count[name.lower()[:-1]] += 1
        color = _pick_color(name, fiber_count[name.lower()[:-1]])
        scatter = ax.scatter(
            df["Lats"][df["NormVols"] != 0],
            df["Rostral"][df["NormVols"] != 0],
            -1 * df["Depth"][df["NormVols"] != 0],
            s=1,
            color=color,
            alpha=1,
        )
        ax.set_proj_type("persp", focal_length=0.2)
        ax.set_xlim(-500, 400)
        ax.set_ylim(0, 1000)
        ax.set_zlim(-400, 0)
        # plt.figure(dpi=300)
        fig.savefig(f"{good_guys}.eps", format="eps")

    if medoid:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        for name, df in data.items():
            if name.lower()[:-1] not in good_guys:
                continue
            color = _pick_color(name)
            scatter = ax.scatter(
                df["Lats"][df["NormVols"] != 0].median(),
                df["Rostral"][df["NormVols"] != 0].median(),
                -1 * df["Depth"][df["NormVols"] != 0].median(),
                s=10,
                color=color,
                alpha=1,
            )
            ax.set_proj_type("persp", focal_length=0.2)
            ax.set_xlim(-500, 400)
            ax.set_ylim(0, 1000)
            ax.set_zlim(-400, 0)


plot_3d(
    data,
    [
        "complex",
        "midline",
    ],
)
plot_3d(
    data,
    [
        "basket",
        "simple",
    ],
)
"""
plot_3d(
    data,
    [
        "basket",
        "simple",
        "complex",
        "midline",
    ],
)
"""


# %% make a 3 plot of a single fiber at a time: used to doublecheck fibers individually

def plot_3d_single(data):

    for name, df in data.items():
        print(name)
        if "complex" not in name.lower():
            continue
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        color = _pick_color(name, 1)
        scatter = ax.scatter(
            df["Lats"][df["NormVols"] != 0],
            df["Rostral"][df["NormVols"] != 0],
            -1 * df["Depth"][df["NormVols"] != 0],
            s=1,
            color=color,
            alpha=0.3,
        )
        ax.set_proj_type("persp", focal_length=0.2)
        ax.set_xlim(-500, 350)
        ax.set_ylim(0, 1000)
        ax.set_zlim(-350, 0)

plot_3d_single(data)


#%% Extended Data Figure 5

# in order to analyze the puncta counts for supp figure five we first
# preprocessed files in FIJI as described in the methods. Once we had our preprocessed
# image files we ran the following script to get pixel counts

# Specifically this is for Extended Data Figure 5e
from PIL import Image
from pathlib import Path
import numpy as np


# lamb1 is my shortcut for superificial laminae I-II
# deep is for laminae III-V
# x is for area/lamina X
lam1_frac_list = []
deep_frac_list = []
x_frac_list = []

file_paths = [
    Path("list of paths here")
]

for file_path in file_paths:
    print(file_path)
    files = [file for file in file_path.glob("*") if "._" not in file.stem[:2]]

    lam1_list = []
    deep_list = []
    ventral_list = []
    for file in files:
        if "puncta" in str(file):
            binary = Image.open(file)
            binary_array = np.array(binary)
        elif "sup" in str(file):
            lam1 = Image.open(file)
            lam1_list.append(lam1)
        elif "deep" in str(file):
            deep = Image.open(file)
            deep_list.append(deep)
        else:
            x = Image.open(file)
            x_array = np.array(x)

    total_lam1 = sum([(binary_array * np.array(lam1)).sum() for lam1 in lam1_list])
    total_deep = sum([(binary_array * np.array(deep)).sum() for deep in deep_list])
    total_x = (binary_array * x_array).sum()
    total = total_lam1 + total_deep + total_x 

    lam1_frac = total_lam1 / total
    deep_frac = total_deep / total

    x_frac = total_x / total
    print("*" * 40)
    print(f"\n{lam1_frac=}\n")
    print(f"{deep_frac=}\n")
    print(f"{x_frac=}\n")
    print("*" * 40)
    lam1_frac_list.append(lam1_frac) 
    deep_frac_list.append(deep_frac)
    x_frac_list.append(x_frac)

