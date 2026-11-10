
"""
Initially drafted this code for cntl-dss analysis, but then made mods for opto data
timing requirements of the different stimuli meant I maintained the same skeleton, but
modified internals of many functions--> so same name with different internal values
This code was used to generate Figure 4 of the paper as well as Extended Data 12.

General structure is to setup the data objects used to generate values included in the
supplemental excels included.
"""

# %% Imports
import spikeinterface.core as si
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import spikeanalysis as sa
import pandas as pd
import seaborn as sns
from matplotlib_venn import venn2, venn2_circles



job_kwargs = dict(n_jobs=7)
si.set_global_job_kwargs(**job_kwargs)

# %% grab datasets for calca and piezo2-> SI objects

calca_DATA_NAME = "Calca-Ai32"
piezo2_DATA_NAME = "Piezo2-Ai32"

analysis_path = Path(r"path to data here")
folders = [folder for folder in analysis_path.glob("*")]
# split data based on how they were named
calca_folders = [folder for folder in folders if "calca" in str(folder.stem)]
piezo2_folders = [folder for folder in folders if "pz" in str(folder.stem)]


def get_data(folders: list):

    data_dict = {}

    for folder in folders:
        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        data_dict[data_name] = {}
        for sub_folder in folder.glob("*"):
            if sub_folder.is_dir() and "no_dup" not in str(sub_folder):
                analyzer = si.load_sorting_analyzer(sub_folder)
            elif sub_folder.is_dir():
                try:
                    bad_analyzer = si.load_sorting_analyzer(sub_folder)
                except:
                    bad_analyzer = None
        data_dict[data_name]["sorting"] = analyzer.sorting
        data_dict[data_name]["analyzer"] = analyzer
        data_dict[data_name]["bad_units"] = bad_analyzer # used to get poor-QC units for supp figure is not inherently evil

    return data_dict


calca_data = get_data(calca_folders)
piezo2_data = get_data(piezo2_folders)

# %% get stimulus data (organized with stimulus event times, lengths, and trial groupings)

# for organization see StimulusData object

def get_stimulus(folders: list):

    stim_dict = {}

    for folder in folders:
        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        stim = sa.StimulusData(folder, recordingless=True)
        stim.get_all_files()
        stim_dict[data_name] = stim
    return stim_dict


calca_stim = get_stimulus(calca_folders)
piezo2_stim = get_stimulus(piezo2_folders)

# %% combine data into my spikeanalysis analysis objects for further calculations

# keep a dictionary organization.

def get_st(
    stim_dict: dict,
    data_dict: dict,
):

    st_dict = {}

    for key, value in data_dict.items():
        print(key)
        stim = stim_dict[key]
        st = sa.SpikeAnalysis()
        st.set_stimulus_data(stim)
        st.set_spike_data_si(value["sorting"])
        st_dict[key] = st

    return st_dict


calca_st = get_st(
    calca_stim,
    calca_data,
)
# just for visualization in the terminal
print(f"\n{piezo2_DATA_NAME} Analysis\n")
piezo2_st = get_st(
    piezo2_stim,
    piezo2_data,
)


# %% isi_curation defnition - specifically redesigned for optogenetic stimulus lengths
# in this case baro = blue laser to colon, skin = blue laser to hind paw


def isi_csa(
    st_dict,
    curate_args=dict(any=False, stims=["Colon-Opto", "Skin-Opto"]),
    excited=True,
):
    csa_list = []
    name_list = []
    baro = False
    skin = False
    if not curate_args["any"]:
        if "stims" not in curate_args:
            baro = True
            skin = True
        else:
            for stim in curate_args["stims"]:
                if stim == "Colon-Opto":
                    baro = True
                elif stim == "Skin-Opto":
                    skin = True
    else:
        baro = False
        skin = False

    if excited is None:
        func = np.abs
        comp = 1
    elif excited:
        func = lambda x: x
        comp = 1
    else:
        func = lambda x: x
        comp = -1

    for name, st in st_dict.items():
        print(name)
        if "Merged-Opto" in st.events.keys():
            del st.events["Merged-Opto"]
        st.get_interspike_intervals()
        st.compute_isi_distribution([30, 30, 30])
        st.compute_isi_responsivity(0.05)

        csa = sa.CuratedSpikeAnalysis(st=st)
        csa.curate_isi(**curate_args) # see CuratedSpikeAnalysis object for explanation
        if len(csa.cluster_ids) == 0:
            continue
        if baro:
            csa.get_raw_psth([-30, 20])
            csa.get_raw_firing_rate(50, [0, 10], "bsl-subtracted", [-30, -1])
            mean_firing_rate = csa.mean_firing_rate["Colon-Opto"]

            sub_mask = (comp * func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
            mask = np.nansum(sub_mask, axis=1) >= 1

            if not skin:
                mfr_opposite = csa.mean_firing_rate["Skin-Opto"]
                sub_mask = np.argmax(mfr_opposite[:, :, :], axis=2)
                other_mask = sub_mask > 13
                mask = np.logical_and(mask, other_mask.squeeze())
            csa.cluster_ids = csa.cluster_ids[mask]
        if len(csa.cluster_ids) == 0: # skip animal if no neurons pass responsivity filter
            continue
        if skin:
            csa.get_raw_psth([-30, 20])
            csa.get_raw_firing_rate(50, [0, 10], "bsl-subtracted", [-30, -1])
            mean_firing_rate = csa.mean_firing_rate["Skin-Opto"]
            sub_mask = (comp * func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
            mask = np.nansum(sub_mask, axis=1) >= 1
            if not baro:
                mfr_opposite = csa.mean_firing_rate["Colon-Opto"]
                sub_mask = np.argmax(mfr_opposite[:, :, :], axis=2)
                other_mask = sub_mask > 13
                mask = np.logical_and(mask, other_mask.squeeze())
            csa.cluster_ids = csa.cluster_ids[mask]
        if len(csa.cluster_ids) == 0:
            continue
        csa_list.append(csa)
        name_list.append(name)
    return csa_list, name_list


# %% Run all possible types (convergent, skin-only, colon-only, colon-inhibited) for both calca and piezo2

conv_calca_st_list, conv_calca_name_list = isi_csa(calca_st, curate_args=dict(any=False), excited=True)
conv_piezo2_st_list, conv_piezo2_name_list = isi_csa(piezo2_st, curate_args=dict(any=False), excited=True)


colon_calca_st_list, colon_calca_name_list = isi_csa(
    calca_st, curate_args=dict(any=False, exclusive=True, stims=["Colon-Opto"]), excited=True
)
colon_piezo2_st_list, colon_piezo2_name_list = isi_csa(
    piezo2_st, curate_args=dict(any=False, exclusive=True, stims=["Colon-Opto"]), excited=True
)

skin_calca_st_list, skin_calca_name_list = isi_csa(
    calca_st, curate_args=dict(any=False, exclusive=True, stims=["Skin-Opto"]), excited=True
)
skin_piezo2_st_list, skin_piezo2_name_list = isi_csa(
    piezo2_st, curate_args=dict(any=False, exclusive=True, stims=["Skin-Opto"]), excited=True
)

conv_calca_st_list_i, conv_calca_name_list_i = isi_csa(calca_st, curate_args=dict(any=False), excited=False)
conv_piezo2_st_list_i, conv_piezo2_name_list_i = isi_csa(piezo2_st, curate_args=dict(any=False), excited=False)


# %% generate heatmaps by merging datasets ensuring all datasets are analyzed with the same parameters
# trace indicates whether heatmap is generated or average trace is generated, title just helps me save files
# without overwriting anything This will be used to generate Figure 4d, e, f, g, j, k, l, m


def global_heatmap(st_list, name_list, c, trace=False, excited=True, stim="Barostat", title=None):

    # merge the data
    merged_st_t = sa.MergedSpikeAnalysis(st_list, name_list)
    merged_st_t.merge_data()
    # calculate stuff
    merged_st_t.get_raw_psth([-30, 20])
    merged_st_t.get_raw_firing_rate(100, [-10, 20], "bsl-subtracted", [-20, -1])

    # return merged_st_t.mean_firing_rate['Skin-Opto']
    # make a plotting object
    plotter = sa.SpikePlotter()
    plotter.set_analysis(merged_st_t)

    if excited:
        func = lambda x: x
        bar = (-5, 5)
        ymin = -0.5
    else:
        func = reversed
        bar = (-2, 2)
        ymin = -4

    if stim == "Colon-Opto" or stim == "Skin-Opto":
        figsize1 = (80, 60)
        figsize2 = (30, 60)
        ylim = 15 if excited else 1
    else:
        figsize1 = (30, 60)
        figsize2 = (100, 60)
        ylim = 3 if excited else 20
    if not trace:
        indices = plotter.plot_raw_firing(
            figsize=figsize1,
            plot_kwargs=dict(
                cmap="vlag",
                fontname="Arial",
                fontsize=40,
            ),  # save=True, format="eps", title=title),
            bar=bar,
            show_stim=15,
            indices=True,
        )
        plotter.plot_raw_firing(
            figsize=figsize1,
            sorting_index=list(func(list(indices[stim]))),
            plot_kwargs=dict(
                cmap="vlag",
                fontname="Arial",
                fontsize=80,
            ),  # save=True, format="eps", title=title),
            bar=bar,
            show_stim=False,
        )
        if not excited and stim == "Barostat":
            plotter.plot_raw_firing(
                figsize=figsize1,
                sorting_index=list(func(list(indices[stim]))),
                plot_kwargs=dict(
                    cmap="vlag",
                    fontname="Arial",
                    fontsize=20,
                ),  # save=True, format="eps", title=title),
                bar=bar,
                show_stim=False,
            )
    else:
        if "calca" in title:
            colors = {"Colon-Opto": "darkcyan", "Skin-Opto": "deeppink"}
        else:
            colors = {"Colon-Opto": "cyan", "Skin-Opto": "pink"}
        plotter.plot_response_trace(
            "raw",
            by_trialgroup=True,
            show_stim=False,
            sem=True,
            plot_kwargs=dict(ylim=(ymin, ylim), save=True, format="eps", title=title + "resp-trace"),
            colors=colors,
        )


# %% plot the average traces

# Figure 4l colon part
global_heatmap(
    conv_calca_st_list, conv_calca_name_list, "black", trace=True, excited=True, stim="Colon-Opto", title="calca-conv"
)

# Figure 4l skin part
global_heatmap(
    conv_calca_st_list, conv_calca_name_list, "black", trace=True, excited=True, stim="Skin-Opto", title="calca-conv"
)

# Figure 4m colon part
global_heatmap(
    conv_piezo2_st_list, conv_piezo2_name_list, "black", trace=True, excited=True, stim="Colon-Opto", title="piezo-conv"
)

# Figure 4m skin part
global_heatmap(
    conv_piezo2_st_list, conv_piezo2_name_list, "black", trace=True, excited=True, stim="Skin-Opto", title="piezo-conv"
)

# Figure 4f colon part
global_heatmap(
    colon_calca_st_list, colon_calca_name_list, "black", trace=True, excited=True, stim="Colon-Opto", title="calca-colon"
)
# Figure 4f skin part
global_heatmap(
    colon_calca_st_list, skin_calca_name_list, "black", trace=True, excited=True, stim="Skin-Opto", title="calca-skin"
)
# Figure 4g colon part
global_heatmap(
    colon_piezo2_st_list, colon_piezo2_name_list, "black", trace=True, excited=True, stim="Colon-Opto", title="piezo-colon"
)
# Figure 4g skin part
global_heatmap(
    colon_piezo2_st_list, skin_piezo2_name_list, "black", trace=True, excited=True, stim="Skin-Opto", title="piezo-skin"
)

# Extended Data Figure 12l calca colon
global_heatmap(
    skin_calca_st_list, colon_calca_name_list, "black", trace=True, excited=True, stim="Colon-Opto", title="calca-colon"
)
# Extended Data Figure 12l calca skin
global_heatmap(
    skin_calca_st_list, skin_calca_name_list, "black", trace=True, excited=True, stim="Skin-Opto", title="calca-skin"
)
# Extended Data Figure 12m piezo2 colon
global_heatmap(
    skin_piezo2_st_list, colon_piezo2_name_list, "black", trace=True, excited=True, stim="Colon-Opto", title="piezo-colon"
)
# Extended Data Figure 12m piezo2 skin
global_heatmap(
    skin_piezo2_st_list, skin_piezo2_name_list, "black", trace=True, excited=True, stim="Skin-Opto", title="piezo-skin"
)


# %% plot the heatmaps

# Figure 4d
global_heatmap(
    colon_calca_st_list, colon_calca_name_list, "black", trace=False, excited=True, stim="Colon-Opto", title="calca-colon"
)
# Figure 4e
global_heatmap(
    colon_piezo2_st_list, colon_piezo2_name_list, "black", trace=False, excited=True, stim="Colon-Opto", title="piezo-colon"
)

# Figure 4j
global_heatmap(
    conv_calca_st_list, conv_calca_name_list, "black", trace=False, excited=True, stim="Colon-Opto", title="calca-conv"
)
# Figure 4k
global_heatmap(
    conv_piezo2_st_list, conv_piezo2_name_list, "black", trace=False, excited=True, stim="Colon-Opto", title="piezo-conv"
)


# Extended Data Figure 12j
global_heatmap(
    skin_calca_st_list, skin_calca_name_list, "black", trace=False, excited=True, stim="Skin-Opto", title="calca-skin"
)

# Extended Data Figure 12k
global_heatmap(
    skin_piezo2_st_list, skin_piezo2_name_list, "black", trace=False, excited=True, stim="Skin-Opto", title="piezo-skin"
)


# %% create a venn diagram based on our counts
# This creates two solid colors with overlaps. To get the strip for the middle of the venn diagram need
# to fix later. 

# Figure 4c

# Calca part of figure
fig, ax = plt.subplots(
    figsize=(10, 10),
)

v = venn2(
    (21, 30, 77), # counts
    set_labels=("Colon-only", "Skin-only", "Convergent"),
    set_colors=("darkcyan", "deeppink"),
    alpha=0.7,
    ax=ax,
)
c = venn2_circles((21, 30, 77), linestyle="-", linewidth=5, ax=ax)
for label in v.subset_labels:
    label.set_text("")
for label in v.set_labels:
    label.set_text("")

plt.figure(dpi=300)
fig.savefig("calca_venn.eps", format="eps")

# Piezo2 part
fig, ax = plt.subplots(
    figsize=(10, 10),
)
v = venn2(
    (17, 28, 158), # counts piezo2
    set_labels=("Colon-only", "Skin-only", "Convergent"),
    set_colors=("cyan", "pink"),
    alpha=0.7,
    ax=ax,
)
c = venn2_circles((17, 28, 158), linestyle="-", linewidth=5, ax=ax)
for label in v.subset_labels:
    label.set_text("")
for label in v.set_labels:
    label.set_text("")

plt.figure(dpi=300)
fig.savefig("piezo_venn.eps", format="eps")

# %% plot isi distribution
# Figure 4r & 4s


def plot_dist_across_stim(st_list, name_list, unit=None, title=''):

    for idx, st in enumerate(st_list):
        st.get_interspike_intervals()
        st.compute_event_interspike_intervals(time_ms=100)
        isi = st.isi
        event_list = []
        bsl_list = []
        for stim_name, stim_isi in isi.items():
            print(stim_name)
            # we trialed an opto combo dataset where we fused colon and skin as trial groups rather
            # than unique stimuli. Didn't like this so skip this so we don't double count anything
            if stim_name == "Opto-Combo":
                continue
            bsl_isi = stim_isi["bsl_isi"].sum(1)
            event_isi = stim_isi["isi"].sum(1)
            bins = stim_isi["bins"]
            bsl_list.append(bsl_isi)
            event_list.append(event_isi)

        final_bsl = np.add(*bsl_list)
        colors = ["cyan", "pink"] # are for ease of seeing--need to be coorelated to actual stimulus type for consistency. Can be changed.

        for unit_index in range(final_bsl.shape[0]):
            if unit is not None:
                if unit_index != unit:
                    continue
            # print(unit_index)
            fig, ax = plt.subplots(figsize=(10, 10))
            final_bsl_values = final_bsl[unit_index] / final_bsl[unit_index].sum()
            if final_bsl_values.sum() == 0:
                continue
            ax.stairs(final_bsl_values, edges=bins, color="black", fill=True, alpha=0.7)
            for event_index, event in enumerate(event_list):

                final_event_values = event[unit_index] / event[unit_index].sum()
                if final_event_values.sum() == 0:
                    continue
                ax.stairs(final_event_values, edges=bins, color=colors[event_index], fill=True, alpha=0.7)
            ax.tick_params(which="major", length=10, width=4, labelsize=8)
            # plt.title(f"{name_list[idx]}-{unit_index}")
            sns.despine()
            plt.figure(dpi=300)
            fig.savefig(f"{title}.eps", format="eps", dpi=300)

# Figure 3r
# dataset name not crucial, but could be added if we wanted to name file by uncommenting code above
plot_dist_across_stim(conv_calca_st_list[-1:], None, 26, "isi_calca") # for the paper we took neuron index 26 of the -1 dataset
# Figure 3s
plot_dist_across_stim([conv_piezo2_st_list[4]], None,13, "isi_piezo2") # for the paper we took neuron index 13 from 4 dataset

# %% get depths function Figure 4a/b

# ZM only analyzed this data so to correct depths we subtract 1100 from each for the depth of the 
# micromanipulator. This block only creates the functions to get the depths later.


def get_depth_list(calca_name_list, calca_st_list, calca_data):
    # poorly named arguments as this is just name list and st list but no need to fix. This function
    # is used for both piezo2 and calca
    depth_list = []
    for name, st in zip(calca_name_list, calca_st_list):
        analyzer = calca_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        depths = sub_analyzer.get_extension("unit_locations").get_data()[:, 1] - 1100 # SI depths from monopolar triangulation
        if len(depths) == 0: # if animal had no responsive units skip to not break the code
            continue
        depth_list.append(depths)

    spike_list = []
    weights = [] # to allow for normalization by spike counts/ animal
    for name, st in zip(calca_name_list, calca_st_list):
        analyzer = calca_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        depths = sub_analyzer.get_extension("spike_locations").get_data()["y"] - 1100 # SI spike depths from COM
        if len(depths) == 0: # if animal had no responsive units skip to not break the code
            continue
        total_spikes = len(depths)
        weights.append(total_spikes)
        spike_list.append(depths)
    return depth_list, weights, spike_list

# %% calculate depths for all possible subcategory Figure 4a/b

conv_calca_depth_list, conv_calca_weight_list, conv_calca_spike_list = get_depth_list(
    conv_calca_name_list, conv_calca_st_list, calca_data
)
conv_piezo2_depth_list, conv_piezo2_weight_list, conv_piezo2_spike_list = get_depth_list(
    conv_piezo2_name_list, conv_piezo2_st_list, piezo2_data
)

colon_calca_depth_list, colon_calca_weight_list, colon_calca_spike_list = get_depth_list(
    colon_calca_name_list, colon_calca_st_list, calca_data
)
colon_piezo2_depth_list, colon_piezo2_weight_list, colon_piezo2_spike_list = get_depth_list(
    colon_piezo2_name_list, colon_piezo2_st_list, piezo2_data
)

skin_calca_depth_list, skin_calca_weight_list, skin_calca_spike_list = get_depth_list(
    skin_calca_name_list, skin_calca_st_list, calca_data
)
skin_piezo2_depth_list, skin_piezo2_weight_list, skin_piezo2_spike_list = get_depth_list(
    skin_piezo2_name_list, skin_piezo2_st_list, piezo2_data
)

conv_calca_depth_list_i, conv_calca_weight_list_i, conv_calca_spike_list_i = get_depth_list(
    conv_calca_name_list, conv_calca_st_list, calca_data
)
conv_piezo2_depth_list_i, conv_piezo2_weight_list_i, conv_piezo2_spike_list_i = get_depth_list(
    conv_piezo2_name_list, conv_piezo2_st_list, piezo2_data
)

# %% Divide data into exclusive groups (not used in paper)
depth_dict = {
    "PIEZO2_Skin": skin_piezo2_depth_list,
    "CALCA_Skin": skin_calca_depth_list,
    "PIEZO2_Colon": colon_piezo2_depth_list,
    "CALCA_Colon": colon_calca_depth_list,
    "PIEZO2_Conv": conv_piezo2_depth_list,
    "CALCA_Conv": conv_calca_depth_list,
}


spikes_dict = {
    "PIEZO2_Skin": skin_piezo2_spike_list,
    "CALCA_Skin": skin_calca_spike_list,
    "PIEZO2_Colon": colon_piezo2_spike_list,
    "CALCA_Colon": colon_calca_spike_list,
    "PIEZO2_Conv": conv_piezo2_spike_list,
    "CALCA_Conv": conv_calca_spike_list,
}
weights_dict = {
    "PIEZO2_Skin": skin_piezo2_weight_list,
    "CALCA_Skin": skin_calca_weight_list,
    "PIEZO2_Colon": colon_piezo2_weight_list,
    "CALCA_Colon": colon_calca_weight_list,
    "PIEZO2_Conv": conv_piezo2_weight_list,
    "CALCA_Conv": conv_calca_weight_list,
}
# %% divide data into genotype (used in 4a)
depth_dict = {
    "Calca": conv_calca_depth_list + colon_calca_depth_list + skin_calca_depth_list + conv_calca_depth_list_i,
    "Piezo2": conv_piezo2_depth_list + colon_piezo2_depth_list + skin_piezo2_depth_list + conv_piezo2_depth_list_i,
}

spikes_dict = {
    "Calca": conv_calca_spike_list + colon_calca_spike_list + skin_calca_spike_list + conv_calca_spike_list_i,
    "Piezo2": conv_piezo2_spike_list + colon_piezo2_spike_list + skin_piezo2_spike_list + conv_piezo2_spike_list_i,
}

weights_dict = {
    "Calca": conv_calca_weight_list + colon_calca_weight_list + skin_calca_weight_list + conv_calca_weight_list_i,
    "Piezo2": conv_piezo2_weight_list + colon_piezo2_weight_list + skin_piezo2_weight_list + conv_piezo2_weight_list_i,
}


# %% plot depths
def plot_depth(depths, spikes, total_spikes=None, color_list=["green", "gray", "blue"], bin_size_um=25):

    fig = plt.figure(layout="constrained", figsize=(25, 20))
    ax = fig.add_subplot()
    # x.set_aspect('equal')
    ax_histy = ax.inset_axes(
        [1.05, 0, 0.2, 1],
    )
    ax_histy.tick_params(axis="y", labelleft=False)

    len_list = []
    name_list = []
    value_list = []

    for name, data in depths.items():
        len_list.append(len(np.concatenate(data)))
        name_list.append(name)
        value_list.append(np.concatenate(data))


    # lim_min, lim_max = np.min(value_list), np.max(value_list)

    bins = np.arange(-1125, -275 + bin_size_um, bin_size_um)
    spikes_list = []
    weights_list = []
    names_list = []
    for idx, (name, sub_spikes) in enumerate(spikes.items()):
        final_spikes = np.concatenate(sub_spikes)

        if total_spikes is not None:
            sub_counts = total_spikes[name]

            final_weights = [[1 / sub_counts[i]] * len(sub_spikes[i]) for i in range(len(sub_spikes))]
        else:
            final_weights = np.ones((len(final_spikes)))

        spikes_list.append(final_spikes)
        weights_list.append(np.concatenate(final_weights))
        names_list.append([name] * len(final_spikes))

    data = pd.DataFrame(
        {
            "spikes": np.concatenate(spikes_list),
            "weights": np.concatenate(weights_list),
            "names": np.concatenate(names_list),
        }
    )

    parts = ax.violinplot(value_list, showextrema=False)

    def adjacent_values(vals, q1, q3):
        upper_adjacent_value = q3 + (q3 - q1) * 1.5
        upper_adjacent_value = np.clip(upper_adjacent_value, q3, vals[-1])

        lower_adjacent_value = q1 - (q3 - q1) * 1.5
        lower_adjacent_value = np.clip(lower_adjacent_value, vals[0], q1)
        return lower_adjacent_value, upper_adjacent_value

    for idx, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(color_list[idx])
        pc.set_edgecolor(color_list[idx])
    quartile1_list = []
    quartile3_list = []
    medians_list = []
    for value in value_list:

        quartile1, medians, quartile3 = np.nanpercentile(value, [25, 50, 75])
        quartile1_list.append(quartile1)

        medians_list.append(medians)
        quartile3_list.append(quartile3)
    quartile1 = np.array(quartile1_list)
    quartile3 = np.array(quartile3_list)
    medians = np.array(medians_list)

    whiskers = np.array(
        [
            adjacent_values(np.sort(sorted_array), q1, q3)
            for sorted_array, q1, q3 in zip(value_list, quartile1, quartile3)
        ]
    )
    whiskers_min, whiskers_max = whiskers[:, 0], whiskers[:, 1]
    inds = np.arange(1, len(medians) + 1)
    ax.scatter(inds, medians, marker="o", color="white", s=30, zorder=3)
    colors = [[color_list[i]] * len_list[i] for i in range(len(value_list))]
    x_pts = np.concatenate([(i + 1) * np.ones((len_list[i])) for i in range(len(len_list))])
    x_pts = [i + (np.random.randn(1) * 0.03) for i in x_pts]
    ax.scatter(
        x_pts,
        [sub_value for value in value_list for sub_value in value],
        color=[sub_color for cl in colors for sub_color in cl],
    )
    ax.vlines(inds, quartile1, quartile3, color="k", linestyle="-", lw=5)
    ax.vlines(inds, whiskers_min, whiskers_max, color="k", linestyle="-", lw=1)

    ax.set_xticks([y + 1 for y in range(len(value_list))], labels=name_list)

    ax.spines["right"].set_visible(False)
    ax_histy.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_histy.spines["top"].set_visible(False)
    # plt.tight_layout()

    plt.figure(dpi=300)
    plt.show()


plot_depth(
    depth_dict,
    spikes_dict,
    weights_dict,
    bin_size_um=25,
    color_list=["pink", "deeppink", "cyan", "darkcyan", "gray", "darkgray"],
)
# %%
from scipy.stats import ks_2samp


def plot_depth_kdeonly(
    depths, spikes, total_spikes=None, color_list=["green", "gray", "blue"], bin_size_um=25, stats=False
):
    # plt.rc('axes', titlesize=20)     # fontsize of the axes title
    # plt.rc('axes', labelsize=20)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial"]
    fig, ax = plt.subplots(figsize=(8, 8))

    len_list = []
    name_list = []
    value_list = []

    for name, data in depths.items():
        len_list.append(len(np.concatenate(data)))
        name_list.append(name)
        value_list.append(np.concatenate(data))

    spikes_list = []
    weights_list = []
    names_list = []
    for idx, (name, sub_spikes) in enumerate(spikes.items()):
        final_spikes = np.concatenate(sub_spikes)

        if total_spikes is not None:
            sub_counts = total_spikes[name]

            final_weights = [[1 / sub_counts[i]] * len(sub_spikes[i]) for i in range(len(sub_spikes))]
        else:
            final_weights = np.ones((len(final_spikes)))

        spikes_list.append(final_spikes)
        weights_list.append(np.concatenate(final_weights))
        names_list.append([name] * len(final_spikes))
    if stats:
        ks_pvalue = []
        for _ in range(10000):
            thousand_samples_0 = np.random.randint(0, len(spikes_list[0]), size=1000)
            thousand_samples_1 = np.random.randint(0, len(spikes_list[1]), size=1000)
            ks_pvalue.append(ks_2samp(spikes_list[0][thousand_samples_0], spikes_list[1][thousand_samples_1]).pvalue)
        print(np.mean(ks_pvalue))
        return

    data = pd.DataFrame(
        {
            "spikes": np.concatenate(spikes_list),
            "weights": np.concatenate(weights_list),
            "names": np.concatenate(names_list),
        }
    )

    a = sns.kdeplot(
        data,
        y="spikes",
        hue="names",
        palette=["darkorchid", "powderblue"],
        weights="weights",
        fill=False,
        ax=ax,
        alpha=1,
    )
    # a = sns.kdeplot(
    #    data, y="spikes", hue="names", palette=['black', 'white'], weights="weights", fill=True, ax=ax, alpha=0.7
    # )
    a.tick_params(which="major", length=10, width=4, labelsize=8)
    ax.legend_.remove()
    ax.xaxis.label.set_visible(False)
    ax.yaxis.label.set_visible(False)
    # plt.ylim(-1500,0)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    # plt.tight_layout()
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)
    plt.figure(dpi=300)
    fig.savefig("piezo-calca-spikes.eps", format="eps", dpi=300)
    plt.show()


plot_depth_kdeonly(
    depth_dict,
    spikes_dict,
    weights_dict,
    bin_size_um=25,
    color_list=["black", "silver"],
    stats=True,
)
# %% helper function


def sub_dict(d, sub_keys):

    new_dict = {k: v for k, v in d.items() if k in sub_keys}

    return new_dict


plot_depth(
    sub_dict(depth_dict, ["PIEZO2_Skin", "CALCA_Skin"]),
    sub_dict(spikes_dict, ["PIEZO2_Skin", "CALCA_Skin"]),
    sub_dict(weights_dict, ["PIEZO2_Skin", "CALCA_Skin"]),
    bin_size_um=25,
    color_list=["pink", "deeppink"],
)

plot_depth(
    sub_dict(depth_dict, ["PIEZO2_Conv", "CALCA_Conv"]),
    sub_dict(spikes_dict, ["PIEZO2_Conv", "CALCA_Conv"]),
    sub_dict(weights_dict, ["PIEZO2_Conv", "CALCA_Conv"]),
    bin_size_um=25,
    color_list=["lightgray", "gray"],
)

plot_depth(
    sub_dict(depth_dict, ["PIEZO2_Colon", "CALCA_Colon"]),
    sub_dict(spikes_dict, ["PIEZO2_Colon", "CALCA_Colon"]),
    sub_dict(weights_dict, ["PIEZO2_Colon", "CALCA_Colon"]),
    bin_size_um=25,
    color_list=["cyan", "darkcyan"],
)


# %% csa_dict generator
# for historical reasons my average firing function takes a dict instead of 2 lists so 
# helper function to convert all the lists into dicts


def make_csa_dict(st_list, name_list):

    return {k: v for k, v in zip(name_list, st_list)}


conv_calca_csa = make_csa_dict(conv_calca_st_list, conv_calca_name_list)
skin_calca_csa = make_csa_dict(skin_calca_st_list, skin_calca_name_list)
colon_calca_csa = make_csa_dict(colon_calca_st_list, colon_calca_name_list)
conv_calca_csa_i = make_csa_dict(conv_calca_st_list_i, conv_calca_name_list_i)

conv_piezo2_csa = make_csa_dict(conv_piezo2_st_list, conv_piezo2_name_list)
skin_piezo2_csa = make_csa_dict(skin_piezo2_st_list, skin_piezo2_name_list)
colon_piezo2_csa = make_csa_dict(colon_piezo2_st_list, colon_piezo2_name_list)
conv_piezo2_csa_i = make_csa_dict(conv_piezo2_st_list_i, conv_piezo2_name_list_i)


# %% calculate firing rate auc/max/mean/min

# Figure 4h,i,n,o,p,q
def average_firing(st_dict, mode="auc", stim="Barostat", latency_s=np.inf):

    final_max_firing = []

    if mode == "auc":
        func = np.nansum
    elif mode == "mean":
        func = np.nanmean
    elif mode == "min":
        func = np.nanmin
    else:
        func = np.nanmax

    data = []
    data_pts = []
    animal_code = []
    percent_above = []

    for key, value in st_dict.items():

        value.get_raw_psth([-30, 30])

        value.get_raw_firing_rate(100, [0, 10], "bsl-subtracted", [-20, -1])

        mean_firing_rate = value.mean_firing_rate[stim]

        if stim == "Strokea":
            max_indices = np.argmax(mean_firing_rate[:, :, :], axis=2)

            max_mean_firing_rate = np.zeros((mean_firing_rate.shape[0]))
            for neuron in range(mean_firing_rate.shape[0]):
                if len(max_indices.squeeze().shape) == 0:
                    index = max_indices.squeeze()
                else:
                    index = max_indices.squeeze()[neuron]
                max_mean_firing_rate[neuron] = func(mean_firing_rate[neuron, :, index - 3 : index + 4])
            max_mean_firing_rate = max_mean_firing_rate[:, None]

        else:
            max_mean_firing_rate = func(mean_firing_rate, axis=2)

        if max_mean_firing_rate.shape[0] > 0:
            animal_code.append(key)
            mean_max_mean_firing_rate = np.nanmean(max_mean_firing_rate, axis=0)
            final_max_firing.append(mean_max_mean_firing_rate)
            data_pts.append(max_mean_firing_rate.shape[0])
            data.append(max_mean_firing_rate)

        # if we decide to keep individual neurons. Not likely

        elif max_mean_firing_rate.shape[0] == 1:
            mean_max_mean_firing_rate = max_mean_firing_rate[0]
            final_max_firing.append(mean_max_mean_firing_rate)
            data_pts.append(1)
            data.append(max_mean_firing_rate)

        # if we don't have 2 or more neurons (one in the case of the elif) then we need to skip this animal
        else:
            continue

        # get max values
        max_values = np.max(mean_firing_rate[:, :, :], axis=2)

        # calcium imaging from Ghitani et al. 2025--used 3.5-10% depending on expt
        # also Rocio Servin-Vences et al. 2025-used 5% as a measure of peak
        bins_above_five_percent_max = mean_firing_rate[:, 0, :] > (0.67 * max_values)

        percent_stim_above = np.sum(bins_above_five_percent_max, axis=1) / bins_above_five_percent_max.shape[1]
        percent_above.append(percent_stim_above)
    # if len(percent_above) > 0:
    #   percent_above = np.concatenate(percent_above)

    final_data = np.vstack(data)
    return final_max_firing, final_data, data_pts, animal_code, percent_above


# %%
# Figure 4h/4i calca
calca_colon_firing = average_firing(
    colon_calca_csa,
    mode="max",
    # z_score=True,
    stim="Colon-Opto",
    # latency_s=3,
)
# Figure 4h/i piezo2
piezo2_colon_firing = average_firing(
    colon_piezo2_csa,
    mode="max",
    # z_score=True,
    stim="Colon-Opto",
    # latency_s=3,
)

# %% Calculate means and maxes 4n,o,p,q

## maxes 4n and 4o
# Figure 4n colon
calca_conv_firing = average_firing(
    conv_calca_csa,
    mode="max",
    # z_score=True,
    stim="Colon-Opto",
    # latency_s=3,
)

# Figure 4n skin
calca_conv_firing_skin = average_firing(
    conv_calca_csa,
    mode="max",
    # z_score=True,
    stim="Skin-Opto",
    # latency_s=3,
)

# Figure 4o colon
piezo2_conv_firing = average_firing(
    conv_piezo2_csa,
    mode="max",
    # z_score=True,
    stim="Colon-Opto",
    # latency_s=3,
)

# Figure 4o skin
piezo2_conv_firing_skin = average_firing(
    conv_piezo2_csa,
    mode="max",
    # z_score=True,
    stim="Skin-Opto",
    # latency_s=3,
)
## means 4p and 4q
# Figure 4p colon
calca_conv_firing = average_firing(
    conv_calca_csa,
    mode="mean",
    # z_score=True,
    stim="Colon-Opto",
    # latency_s=3,
)

# Figure 4p skin
calca_conv_firing_skin = average_firing(
    conv_calca_csa,
    mode="mean",
    # z_score=True,
    stim="Skin-Opto",
    # latency_s=3,
)

# Figure 4q colon
piezo2_conv_firing = average_firing(
    conv_piezo2_csa,
    mode="mean",
    # z_score=True,
    stim="Colon-Opto",
    # latency_s=3,
)

# Figure 4q skin
piezo2_conv_firing_skin = average_firing(
    conv_piezo2_csa,
    mode="mean",
    # z_score=True,
    stim="Skin-Opto",
    # latency_s=3,
)


u8888
# %% skin 
# Extended Data Figure 12n/o
# Extended data 12n calca
calca_skin_firing = average_firing(
    skin_calca_csa,
    mode="max",
    # z_score=True,
    stim="Skin-Opto",
    # latency_s=3,
)
# Extended data 12n/o piezo
piezo2_skin_firing = average_firing(
    skin_piezo2_csa,
    mode="max",
    # z_score=True,
    stim="Skin-Opto",
    # latency_s=3,
)

# %% plot this is only for visualization during intermediate analysis.
# figures generated from exporting values from `average_firing` function above to prism
# this can be used to visualize however

def plot_max_firing(
    firing,
    firing_calca,
    f_color="gray",
    calca_color="green",
    labels=["10mmHg", "35mmHg", "65mmHg", "80mmHg"],
    override_color=[],
):
    import colorsys
    import matplotlib

    def scale_lightness(color, scale_l):
        rgb = matplotlib.colors.ColorConverter.to_rgb(color)
        # convert rgb to hls
        h, l, s = colorsys.rgb_to_hls(*rgb)
        # manipulate h, l, s values and return as rgb
        return colorsys.hls_to_rgb(h, min(1, l * scale_l), s=s)

    fig, ax = plt.subplots(figsize=(20, 20))

    assert len(firing[0]) == len(firing_calca[0])
    assert len(firing[0]) == len(labels)

    final_pt = len(firing[0]) * 2 if len(firing[0]) > 1 else 3

    def prep_data(firing_data, color, start=0):

        stacked_data = np.vstack(firing_data)

        if stacked_data.shape[1] > 1:
            final_pt = 2 * stacked_data.shape[1]
        else:
            final_pt = 3
        flattened_data = stacked_data.flatten(order="F")
        mean_data = np.nanmean(stacked_data, axis=0)
        sem = np.nanstd(stacked_data, axis=0) / np.sqrt(stacked_data.shape[0])
        scale_increment = 1.5 / stacked_data.shape[1]
        if len(labels) != 1:
            colors = [
                scale_lightness(color, scale)
                for scale in [1.5 - (value * scale_increment) for value in range(stacked_data.shape[1])]
            ]
        else:
            colors = [color for _ in range(stacked_data.shape[1])]
        x = np.asarray(range(1, final_pt, 2)) + start
        x_pts = np.concatenate([[(pt + np.random.randn(1) * 0.001)] * stacked_data.shape[0] for pt in x])
        color_pts = np.concatenate([[pt] * stacked_data.shape[0] for pt in colors])

        return flattened_data, mean_data, sem, colors, x, x_pts, color_pts

    calca_data, calca_mean, calca_sem, calca_color, calca_x, calca_pts, calca_color_pts = prep_data(firing_calca, calca_color, 0.8)
    piezo2_data, piezo2_mean, piezo2_sem, piezo2_color, piezo2_x, piezo2_pts, piezo2_color_pts = prep_data(firing, f_color)

    final_trial = np.concatenate(
        (
            calca_data,
            piezo2_data,
        )
    )
    final_mean = np.concatenate((calca_mean, piezo2_mean))
    final_sem = np.concatenate((calca_sem, piezo2_sem))
    final_color = np.concatenate((calca_color, piezo2_color))
    x = np.concatenate((calca_x, piezo2_x))
    x_pts = np.concatenate((calca_pts, piezo2_pts))
    if len(override_color) > 0:
        colors_pts = override_color
    else:
        colors_pts = np.concatenate((calca_color_pts, piezo2_color_pts))

    ax.bar(x=x, height=final_mean, color=final_color, alpha=0.5),  # ecolor=['k','k','k','k','g','g','g','g'])
    for pos, y, error, color in zip(x, final_mean, final_sem, final_color):
        ax.errorbar(pos, y, error, capsize=25, color=color)

    ax.scatter(x=x_pts, y=final_trial, color=colors_pts, s=150, alpha=0.8)
    ax.set_xticks([y + 0.5 for y in range(1, final_pt, 2)], labels=labels)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    # ax.set_ylim(-.0000000000001, 0.0000000000001)
    plt.tight_layout()

    plt.figure(dpi=300)
    return calca_data, piezo2_data


_, _ = plot_max_firing(
    piezo2_conv_firing[0], calca_conv_firing[0], f_color="lightgray", calca_color="gray", labels=["Opto-Colon"]
)
_, _ = plot_max_firing(
    piezo2_skin_firing[0], calca_skin_firing[0], f_color="pink", calca_color="deeppink", labels=["Opto-Colon"]
)
_, _ = plot_max_firing(
    piezo2_colon_firing[0], calca_colon_firing[0], f_color="cyan", calca_color="darkcyan", labels=["Opto-Colon"]
)

# %% Trial-Trial Correlations
# Figure 4u,v

def get_corrs(st_list, animal=False, recompute=False):
    colon_list = []
    skin_list = []
    for st in st_list:
        if recompute or not hasattr(st, "correlations"):
            st.get_raw_psth([-30, 30])
            st.get_raw_firing_rate(25, [-1, 25], "bsl-subtracted", [-30, -1])
            st.trial_correlation(window=[0, 1], time_bin_ms=50, dataset="raw", method="pearson") # see trial_correlation code in spikeanalysis
        if animal:
            colon_list.append(np.squeeze(np.nanmean(st.correlations["Colon-Opto"])))
            skin_list.append(np.squeeze(np.nanmean(st.correlations["Skin-Opto"])))
        else:
            try:
                len(np.squeeze(st.correlations["Colon-Opto"]))

                colon_list.append(np.squeeze(st.correlations["Colon-Opto"]))
            except TypeError:
                pass
            try:
                len(np.squeeze(st.correlations["Skin-Opto"]))
                skin_list.append(np.squeeze(st.correlations["Skin-Opto"]))
            except TypeError:
                pass

    return np.concatenate(colon_list), np.concatenate(skin_list)

# Figure 4u
conv_calca_colon_list, conv_calca_skin_list = get_corrs(conv_calca_st_list, False, True)
conv_calca_corr_dict = {"Colon": conv_calca_colon_list, "Skin": conv_calca_skin_list}
# Figure 4v
conv_piezo2_colon_list, conv_piezo2_skin_list = get_corrs(conv_piezo2_st_list, False, True)
conv_piezo2_corr_dict = {"Colon": conv_piezo2_colon_list, "Skin": conv_piezo2_skin_list}



# %% Determine correlation of colon response and skin response
# Figure 4t

# general strategy as explained in methods is we divide each stimulus time period into tiny sub-chunks
# we then look for correlations in the subwindows 
import copy


def similarity_score2(
    st_list,
):

    corrs_list = []
    n_neurons_list = []
    for st in st_list:
        st.get_raw_psth([-30, 30])
        st.get_raw_firing_rate(50, [0, 10], "bsl-subtracted", [-20, -1])

        colon_mfr = st.mean_firing_rate["Colon-Opto"]
        skin_mfr = st.mean_firing_rate["Skin-Opto"]

        all_data = np.concatenate((colon_mfr, skin_mfr), axis=1)
        n_neurons = all_data.shape[0]
        n_neurons_list.append(n_neurons)
        for neuron_idx in range(n_neurons):
            final_neuron_corr = []
            for times in [(0, 40), (40, 80), (80, 120), (120, 160), (160, 200)]:
                neuron_corr = np.corrcoef(all_data[neuron_idx, :, times[0] : times[1]])[0, 1]
                final_neuron_corr.append(neuron_corr)
            final_neuron_corr.append(
                np.mean(colon_mfr[neuron_idx, 0, 100:200]) - np.mean(skin_mfr[neuron_idx, 0, 100:200])
            )
            corrs_list.append(final_neuron_corr)

    sim = np.vstack(corrs_list)
    mean_pop_diff = np.abs(sim[:, -1]).mean()
    onset = (
        (sim[:, 0] > 0.1)
        & ((sim[:, -1] < mean_pop_diff) & (sim[:, -1] > -1 * mean_pop_diff))
        & np.logical_not(sim[:, -4:-1].mean(1) > 0.1)
    )
    sustained = (sim[:, -4:-1].mean(1) > 0.1) & ((sim[:, -1] < mean_pop_diff) & (sim[:, -1] > -1 * mean_pop_diff))
    uncorrelated = ~np.logical_or(onset, sustained)
    correlated = np.logical_or(onset, sustained)

    def _corrs(st_list, n_neurons, uncorrelated):
        colon_list = []
        skin_list = []
        for st_idx, st in enumerate(st_list):
            uncorrelated_st = copy.deepcopy(st)
            start = 0
            stop = start + n_neurons[st_idx]
            uncorrelated_st.cluster_ids = uncorrelated_st.cluster_ids[uncorrelated[start:stop]]
            start += stop
            if len(uncorrelated_st.cluster_ids) == 0:
                continue
            uncorrelated_st.get_raw_psth([-30, 30])
            uncorrelated_st.get_raw_firing_rate(25, [0, 1], "bsl-subtracted", [-20, -1])
            uncorrelated_st.trial_correlation(window=[0, 1], time_bin_ms=50, dataset="raw", method="pearson")
            try:
                len(np.squeeze(uncorrelated_st.correlations["Colon-Opto"]))

                colon_list.append(np.squeeze(uncorrelated_st.correlations["Colon-Opto"]))
            except TypeError:
                pass
            try:
                len(np.squeeze(st.correlations["Skin-Opto"]))
                skin_list.append(np.squeeze(uncorrelated_st.correlations["Skin-Opto"]))
            except TypeError:
                pass
        return colon_list, skin_list

    corr_colon, corr_skin = _corrs(st_list, n_neurons_list, correlated)
    uncorr_colon, uncorr_skin = _corrs(st_list, n_neurons_list, uncorrelated)

    return (
        np.concatenate(corr_colon),
        np.concatenate(corr_skin),
        np.concatenate(uncorr_colon),
        np.concatenate(uncorr_skin),
        sum(sustained),
        sum(uncorrelated),
    )


calca_corr_colon, calca_corr_skin, calca_uncorr_colon, calca_uncorr_skin, calca_sustained, calca_uncorr_number = similarity_score2(
    conv_calca_st_list
)
piezo2_corr_colon, piezo2_corr_skin, piezo2_uncorr_colon, piezo2_uncorr_skin, calca_sustained, piezo2_uncorr_number = (
    similarity_score2(conv_piezo2_st_list)
)


# %%
def get_template_metrics(calca_name_list, calca_st_list, calca_data):
    template_list = []
    for name, st in zip(calca_name_list, calca_st_list):
        analyzer = calca_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        templates = sub_analyzer.get_extension("template_metrics").get_data()

        template_list.append(templates)

        df = pd.concat(template_list)
    return df


calca_conv_tm = get_template_metrics(conv_calca_name_list, conv_calca_st_list, calca_data)
calca_colon_tm = get_template_metrics(colon_calca_name_list, colon_calca_st_list, calca_data)
calca_skin_tm = get_template_metrics(skin_calca_name_list, skin_calca_st_list, calca_data)
calca_conv_i_tm = get_template_metrics(conv_calca_name_list_i, conv_calca_st_list_i, calca_data)

piezo2_conv_tm = get_template_metrics(conv_piezo2_name_list, conv_piezo2_st_list, piezo2_data)
piezo2_colon_tm = get_template_metrics(colon_piezo2_name_list, colon_piezo2_st_list, piezo2_data)
piezo2_skin_tm = get_template_metrics(skin_piezo2_name_list, skin_piezo2_st_list, piezo2_data)
piezo2_conv_i_tm = get_template_metrics(conv_piezo2_name_list_i, conv_piezo2_st_list_i, piezo2_data)


# %% Supplemental importants
import spikeinterface.full as si
from spikeinterface.postprocessing.template_similarity import compute_similarity_with_templates_array
from spikeinterface.core.template_tools import get_dense_templates_array


import matplotlib.pyplot as plt

import spikeanalysis as sa

# %% Template similarity code Extended Data Figure 12a,b,c
# comparing extraceullar potential shapes during colon stim and during skin stim


similarity_final = []

folders = [
    "list of folders here"
]


folders = [Path(folder) for folder in folders]

# collect the analyzers
stim_list = []
analyzer_list = []
for folder in folders:
    stim_data = sa.StimulusData(folder)
    stim_data.get_all_files()
    stim_list.append(stim_data)
    analyzer = si.load_sorting_analyzer(folder=folder / "fixed_map/final_analyzer")
    analyzer_list.append(analyzer)

# collect the events
event_list = []
for stim in stim_list:
    event_list.append(stim.digital_events) # opto stored in digital list

# now we need to divide things between times during colon stim and during skin stim
# stim1, sorting1, stim1_recording is during colon stim
# stim2, sorting2, stim2_recording is during skin stim
for idx, analyzer in enumerate(analyzer_list):
    recording = analyzer.recording
    sorting = analyzer.sorting
    sparsity = analyzer.sparsity
    stim1_recordings = []
    stim1_sortings = []
    stim2_recordings = []
    stim2_sortings = []
    for idy, event in enumerate(event_list[idx]["DIGITAL-IN-03"]["events"]):
        start = event
        end = start + event_list[idx]["DIGITAL-IN-03"]["lengths"][idy]
        stim1_recordings.append(recording.frame_slice(start, end))
        stim1_sortings.append(sorting.frame_slice(start, end))
    for idz, sorting1 in enumerate(stim1_sortings):
        sorting1.register_recording(stim1_recordings[idz])
    for idy, event in enumerate(event_list[idx]["DIGITAL-IN-04"]["events"]):
        start = event
        end = start + event_list[idx]["DIGITAL-IN-04"]["lengths"][idy]
        stim2_recordings.append(recording.frame_slice(start, end))
        stim2_sortings.append(sorting.frame_slice(start, end))
    for idz, sorting2 in enumerate(stim2_sortings):
        sorting2.register_recording(stim2_recordings[idz])

    stim1_recording = si.concatenate_recordings(stim1_recordings)
    stim1_sorting = si.concatenate_sortings(stim1_sortings)
    stim2_recording = si.concatenate_recordings(stim2_recordings)
    stim2_sorting = si.concatenate_sortings(stim2_sortings)

    stim1_analyzer = si.create_sorting_analyzer(
        recording=stim1_recording,
        sorting=stim1_sorting,
        format="binary_folder",
        folder=folder / "fixed_map/stim1_analyzer",
        sparsity=sparsity,
    )

    stim2_analyzer = si.create_sorting_analyzer(
        recording=stim2_recording,
        sorting=stim2_sorting,
        format="binary_folder",
        folder=folder / "fixed_map/stim2_analyzer",
        sparsity=sparsity,
    )

    # for comparison we randomly sample our data, we check for waveforms at that time, and then generate the average
    # of those waveforms with templates
    stim1_analyzer.compute(["random_spikes", "waveforms", "templates"])
    stim2_analyzer.compute(["random_spikes", "waveforms", "templates"])
    templates_stim1 = get_dense_templates_array(stim1_analyzer)
    templates_stim2 = get_dense_templates_array(stim2_analyzer)
    sim = compute_similarity_with_templates_array(
        templates_stim1, templates_stim2, "cosine", sparsity=sparsity, other_sparsity=sparsity
    )
    similarity = np.diagonal(sim)
    similarity_final.append(similarity)



# %% qc stuff Extended Data Figure 12 d, e, f, g, h, i
# we extra all the data from a csv file generated in pandas based on our qc categories

# just a helper function
def _dict_helper(sub_dict, key):
    if key in sub_dict:
        return sub_dict[key].cluster_ids
    else:
        return np.array([])

# gives me a lambda function for my dataframes
def def_type(df):
    if df == 2:
        return "responsive"
    elif df == 1:
        return "good"
    else:
        return "bad"

def create_qc_categories(cntl_data, st_conv_i, st_conv, colon_only_st, skin_only_st, title):


    qc_list = []
    for data_set, value in cntl_data.items():
        print(data_set)
        qm = value["analyzer"].get_extension("quality_metrics").get_data()
        good_units = _dict_helper(st_conv_i, data_set)
        good_units = np.concatenate((good_units, _dict_helper(st_conv, data_set)))
        good_units = np.concatenate((good_units, _dict_helper(colon_only_st, data_set)))
        good_units = np.concatenate((good_units, _dict_helper(skin_only_st, data_set)))
        good_units = np.unique(good_units)
        qm["responsive"] = qm.index.isin(good_units)
        qm["responsive"] = qm["responsive"].apply(lambda x: 2 if x else 1)
        qm["bad"] = 0

        bad_qm = value["bad_unit"].get_extension("quality_metrics").get_data()
        bad_qm["bad"] = ~bad_qm.index.isin(qm.index.values)
        bad_qm["responsive"] = 0
        to_add = bad_qm.loc[bad_qm["bad"] == True]
        final_qm = pd.concat((qm, to_add))
        final_qm["type"] = final_qm["responsive"].apply(def_type)
        qc_list.append(final_qm)

    cntl_df = pd.concat(qc_list, ignore_index=True)
    cntl_df["raw_rp_violations"] = cntl_df["rp_violations"] / cntl_df["num_spikes"]
    if title is not None:
            cntl_df.to_csv(title)
    return cntl_df

calca_df = create_qc_categories(calca_data, conv_calca_csa_i, conv_calca_csa, colon_calca_csa, skin_calca_csa, title="calca_qcmetrics.csv")
piezo2_df = create_qc_categories(piezo2_data, conv_piezo2_csa_i, conv_piezo2_csa, colon_piezo2_csa, skin_piezo2_csa, title="piezo2_qcmetrics.csv")

