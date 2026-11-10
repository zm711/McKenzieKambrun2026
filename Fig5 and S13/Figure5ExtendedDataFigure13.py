"""

This code was written to analyze the control vs DSS experiments. 
"""
# %% Import and settings
import spikeinterface.core as si
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import spikeanalysis as sa
import pandas as pd
import seaborn as sns
from scipy.stats import permutation_test, ks_2samp
from matplotlib_venn import venn2, venn2_circles
import pingouin as pg

import spikeinterface.widgets as sw

# set multiprocessing for spikeinterface
job_kwargs = dict(n_jobs=7)
si.set_global_job_kwargs(**job_kwargs)

# bad neurons - assessed manually by plotting waveforms and assessing for poor shape
# we remove them before analysis
clean_up = {
    "17dec242": 147,
    "17dec24": np.array([13, 14, 60, 133, 135]),
    "18dec243": 113,
    "18dec24": 74,
    "31jul24": 43,
    "27nov243": 78,
    "27nov24": 137,
}

# %% util functions


# for permutation testings
def statistic(x, y, axis):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


# util function to convert the list to a dict
# this is because some of my functions take a dict and some take a list
def isi_csa_dict(st_list, st_name):

    return {k: v for k, v in zip(st_name, st_list)}


# %% load analyzer and sorting

analysis_path = Path(r"path to data")
folders = [folder for folder in analysis_path.glob("*")]
# I name my raw data files with dss vs cntl so create data based on this
dss_folders = [folder for folder in folders if "dss" in str(folder.stem)]
cntl_folders = [folder for folder in folders if "cntl" in str(folder.stem)]

# collect spikeinterface analyzers
def get_data(folders: list):
    """
    This function organizes the sorting analyzer and sorting for each dataset
    """

    data_dict = {}

    for folder in folders:
        data_name = folder.stem.split("_")[0].lower()

        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]

        data_dict[data_name] = {}

        for sub_folder in folder.glob("*"):
            if sub_folder.is_dir():

                try:
                    analyzer = si.load_sorting_analyzer(sub_folder / "final_analyzer")
                except:
                    analyzer = si.load_sorting_analyzer(sub_folder / "analyzer_no_dup")
        if data_name in clean_up:
            print("cleaning")
            if data_name == "17dec24":
                for neuron in clean_up["17dec24"]:
                    analyzer = analyzer.select_units(analyzer.unit_ids[analyzer.unit_ids != neuron])
            else:
                analyzer = analyzer.select_units(analyzer.unit_ids[analyzer.unit_ids != clean_up[data_name]])
        data_dict[data_name]["sorting"] = analyzer.sorting
        data_dict[data_name]["analyzer"] = analyzer

    return data_dict


dss_data = get_data(dss_folders)
cntl_data = get_data(cntl_folders)

# %% get StimulusData objects from same folders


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


dss_stim = get_stimulus(dss_folders)
cntl_stim = get_stimulus(cntl_folders)

# %% create a SpikeAnalysis object from my code


def get_st(stim_dict: dict, data_dict: dict):
    """
    combine the StimulusData and sorting data into a SpikeAnalysis
    """

    st_dict = {}

    for key, value in data_dict.items():
        print(key)

        stim = stim_dict[key]

        st = sa.SpikeAnalysis()
        st.set_stimulus_data(stim)
        st.set_spike_data_si(value["sorting"])

        st_dict[key] = st

    return st_dict


dss_st = get_st(
    dss_stim,
    dss_data,
)
print("CNTL DATA")
cntl_st = get_st(
    cntl_stim,
    cntl_data,
)

# %% define the isi curation + firing rate

# to only assess responsive neurons. Criteria described in methods and in line in comments below.

def isi_csa(st_dict, curate_args=dict(any=False, stims=["Colon-Opto", "Skin-Opto"]), excited=True, target="colon"):
    """
    Takes in dict of st's and curate_args kwargs (what would go into a CuratedSpikeAnalysis.curate_isi() funntion)
    """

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
                if stim == "Barostat":
                    baro = True
                elif stim == "Stroke":
                    skin = True
    else:
        baro = False
        skin = False

    # three prong strategy. If excited is None then both excited and inhibted neurons at once
    # if excited return matrix and multipy by 1 do > comparison
    # if excited=False return matrix and multipy by -1 do > comparison
    # this trick lets me use the same > logic for all three conditions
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
        if name == "05jun24":
            continue
        st.get_interspike_intervals()
        st.compute_isi_distribution([6, 40], [1, 1])
        st.compute_isi_responsivity(0.05)
        print(len(st.cluster_ids))
        csa = sa.CuratedSpikeAnalysis(st=st)
        # first we curate by isi responsivity. This filters out a lot of units which are not changing from baseline
        csa.curate_isi(**curate_args)
        # then we curate based on if we are doing baro or stroke
        if baro:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate([10, 500], [[0, 1], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-30, -1]])
            mean_firing_rate = csa.mean_firing_rate["Barostat"]
            # first we make sure neurons reach their peak within a reasonable time frame of balloon dilation
            # some neurons have random bursts in the middle of the stimulus which triggers isi but isn't real
            max_min_indices = np.argmax(comp * (func(mean_firing_rate[:, 1:, :])), axis=2)
            # eighty takes longer to blow up so we need give a little more time
            eighty_bool = max_min_indices[:, 2] < (6.5 / 0.5)

            max_min_bool = np.sum(max_min_indices < (4 / 0.5), axis=1) >= 2  # hard code for baro
            max_min_bool_ = np.logical_and(max_min_bool, eighty_bool)
            # make sure we don't let bursts through
            max_min_bool = np.logical_or(max_min_bool_, eighty_bool)

            # in general visceral neurons do not seem to have low threshold vs high threshold. They have been previously
            # characterized as responded to high pressures if they respond to low so we do checks for this
            mask_35 = (
                np.nansum(comp * np.nansum(func(mean_firing_rate[:, 1:, :]), axis=2) > 0, axis=1) >= 3
            )  # if 35 should do 65 and 80
            if skin and target == "skin":
                mask_35_skin = (
                    np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, 1:, :]), axis=2) > 0, axis=1) >= 3
                )
                mask_35 = np.logical_or(mask_35, mask_35_skin)
            mask_65 = (
                np.nansum(comp * np.nansum(func(mean_firing_rate[:, 2:, :]), axis=2) > 0, axis=1) >= 2
            )  # if 65 should do 80
            if skin and target == "skin":
                mask_65_skin = (
                    np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, 2:, :]), axis=2) > 0, axis=1) >= 2
                )
                mask_65 = np.logical_or(mask_65, mask_65_skin)
            mask = np.logical_or(mask_35, mask_65)
            eighty_bool_auc = np.nansum(comp * np.nansum(func(mean_firing_rate[:, 3:, :]), axis=2) > 0, axis=1) >= 1
            if skin and target == "skin":
                eight_bool_auc_skin = (
                    np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, 3:, :]), axis=2) > 0, axis=1) >= 1
                )
                eighty_bool_auc = np.logical_or(eighty_bool_auc, eight_bool_auc_skin)
            # we can have the situation where a neuron responds to 35 and 80 like normal, but not to 65, which seems suspect
            mask_35_only = np.nansum(comp * np.nansum(func(mean_firing_rate[:, 1:2, :]), axis=2) > 0, axis=1) >= 1
            if skin and target == "skin":
                mask_35_only_skin = (
                    np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, 1:2, :]), axis=2) > 0, axis=1) >= 1
                )
                mask_35_only = np.logical_or(mask_35_only, mask_35_only_skin)
            filter_35 = np.logical_xor(eighty_bool_auc, mask_35_only)
            eighty_bool_auc = np.logical_and(filter_35, eighty_bool_auc)
            mask = np.logical_or(mask, eighty_bool_auc)
            # mask = np.logical_and(mask, eighty_bool_auc)
            # look for naughty neurons and then flip to find good neurons
            opposite_mask = np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, 1:, :]), axis=2) > 0, axis=1) >= 1
            mask = np.logical_and(mask, ~opposite_mask)

            # look for neurons that are over-responsive at 10 vs other pressures
            ten_mask = np.argmax(np.nansum(comp * func(mean_firing_rate), axis=2), axis=1) != 0

            final_mask = np.logical_and(max_min_bool, mask)
            final_mask = np.logical_and(final_mask, ten_mask)
            csa.cluster_ids = csa.cluster_ids[final_mask]
        # if we curate away our neurons the code will fail so do an intermediate check
        if len(csa.cluster_ids) == 0:
            print(f"\n{name}\n")
            continue
        if baro and not skin:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate([10, 500], [[0, 1], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-30, -1]])
        if skin:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate([10, 500], [[0, 1], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-30, -1]])
            mean_firing_rate = csa.mean_firing_rate["Stroke"]
            sub_mask = (comp * func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
            mask = np.nansum(sub_mask, axis=1) >= 1
            if baro and target == "colon-double":
                opposite_mask = (
                    np.nansum((-1 * comp * func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0, axis=1) >= 1
                )
                mask = np.logical_or(opposite_mask, mask)
            csa.cluster_ids = csa.cluster_ids[mask]
        print("final count: ", len(csa.cluster_ids))
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        csa_list.append(csa)
        name_list.append(name)
    return csa_list, name_list


# %% cleanup manual

# here is where we take the cleanup_list from above and ensure neurons confirmed as poorly formed
# are removed from further analysis
def cleanup(st_list, name_list, cleanup_list):
    index = []
    for name in cleanup_list:
        try:
            index.append(name_list.index(name))

        except ValueError:
            pass
    new_st_list = [item for idx, item in enumerate(st_list) if idx not in index]
    new_name_list = [item for idx, item in enumerate(name_list) if idx not in index]

    return new_st_list, new_name_list


# %% split for convergence vs single stim

EXCITED = True
# these datasets pass code filter but on manual inspection they are animals with single neurons that aren't actually
# time-locked

# additional data removal for datasets with < 2 neurons or units that passed ISI but upon manual review
# are just not responsive
removal_conv = ["27nov24", "21may24"]
removal_colon = ["04dec24", "18dec24", "27nov242", "27nov243", "30jul24", "21may24"]

dss_st_list, dss_name_list_conv = isi_csa(dss_st, curate_args=dict(any=False), excited=True, target="colon")
dss_st_list, dss_name_list_conv = cleanup(dss_st_list, dss_name_list_conv, removal_conv)
cntl_st_list, cntl_name_list_conv = isi_csa(cntl_st, curate_args=dict(any=False), excited=True, target="colon")
cntl_st_list, cntl_name_list_conv = cleanup(cntl_st_list, cntl_name_list_conv, removal_conv)

cntl_colon_only, cntl_name_list_colon = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Barostat"]), excited=True
)
cntl_colon_only, cntl_name_list_colon = cleanup(cntl_colon_only, cntl_name_list_colon, removal_colon)

dss_colon_only, dss_name_list_colon = isi_csa(
    dss_st, curate_args=dict(any=False, exclusive=True, stims=["Barostat"]), excited=True
)
dss_colon_only, dss_name_list_colon = cleanup(dss_colon_only, dss_name_list_colon, removal_colon)

cntl_skin_only, cntl_name_list_skin = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Stroke"]), excited=True
)

dss_skin_only, dss_name_list_skin = isi_csa(
    dss_st, curate_args=dict(any=False, exclusive=True, stims=["Stroke"]), excited=True
)

dss_st_list_i, dss_name_list_conv_i = isi_csa(dss_st, curate_args=dict(any=False), excited=False, target="colon-double")
cntl_st_list_i, cntl_name_list_conv_i = isi_csa(
    cntl_st, curate_args=dict(any=False), excited=False, target="colon-double"
)

# make dict versions too

dss_st_conv = isi_csa_dict(dss_st_list, dss_name_list_conv)
cntl_st_conv = isi_csa_dict(cntl_st_list, cntl_name_list_conv)

dss_skin_only_st = isi_csa_dict(dss_skin_only, dss_name_list_skin)
cntl_skin_only_st = isi_csa_dict(cntl_skin_only, cntl_name_list_skin)

dss_colon_only_st = isi_csa_dict(dss_colon_only, dss_name_list_colon)
cntl_colon_only_st = isi_csa_dict(cntl_colon_only, cntl_name_list_colon)

dss_st_conv_i = isi_csa_dict(dss_st_list_i, dss_name_list_conv_i)
cntl_st_conv_i = isi_csa_dict(cntl_st_list_i, cntl_name_list_conv_i)

# %% define global heatmap function

# as stated previously this function this function handles running datasets with the same parameters to ensure
# all animals are analyzed the same way. Then it handles plotting parameters depending on whether a colon response
# is being assessed or a skin response and excited vs inhibited responses. It also saves figures. It is basically 
# just a convenience wrapper.

# trace= True gives average trace; trace=False gives heatmap
def global_heatmap(st_list, name_list, c, trace=False, excited=True, stim="Barostat", title=''):

    # merge the data
    merged_st_t = sa.MergedSpikeAnalysis(st_list, name_list)
    merged_st_t.merge_data()
    # calculate stuff
    merged_st_t.get_raw_psth([[-1.5, 3], [-30, 30]])
    merged_st_t.get_raw_firing_rate(
        [20, 500], [[-0.5, 3], [-10, 30]], mode="bsl-subtracted", bsl_window=[[-1.5, -0.1], [-30, -1]]
    )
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
    # because colon has 4 trial groups we need same y, but a longer x to fit trial groups
    # figsize1 is the one which will set the ordering for figsize 2 to keep rows the same across
    # heatmaps
    if stim == "Barostat":
        figsize1 = (100, 60)
        figsize2 = (30, 60)
        ylim = 8 if excited else 1
        title = title + 'BARO'
    else:
        figsize1 = (30, 60)
        figsize2 = (100, 60)
        ylim = 25 if excited else 20
        title = title + "SKIN"
    if not trace:
        indices = plotter.plot_raw_firing(
            figsize=figsize1,
            plot_kwargs=dict(
                cmap="vlag", fontname="Arial", fontsize=40, save=True, format="eps", title=title
            ),
            bar=bar,
            show_stim=False,
            indices=True,
        )
        plotter.plot_raw_firing(
            figsize=figsize2,
            sorting_index=list(func(list(indices[stim]))),
            plot_kwargs=dict(
                cmap="vlag", fontname="Arial", fontsize=80, save=True, format="eps", title=title
            ),
            bar=bar,
            show_stim=False,
        )
        if not excited and stim == "Barostat":
            plotter.plot_raw_firing(
                figsize=figsize1,
                sorting_index=list(func(list(indices[stim]))),
                plot_kwargs=dict(
                    cmap="vlag", fontname="Arial", fontsize=20, save=True, format="eps", title=title
                ),
                bar=bar,
                show_stim=False,
            )
    else:
        plotter.plot_response_trace(
            "raw",
            by_trialgroup=True,
            show_stim=False,
            sem=True,
            plot_kwargs=dict(ylim=(ymin, ylim), save=True, format="eps", title=title),
            colors=c,
        )


# %% plot heatmaps

# Figure 5m (this returns colon and skin organize by colon) - control left
global_heatmap(
    cntl_st_list,
    cntl_name_list_conv,
    c="black",
    trace=False,
    excited=EXCITED,
    stim="Barostat",
    title = "convergent-excited-cntl"
)

# Figure 5m (this returns colon and skin organized by colon) - DSS right
global_heatmap(
    dss_st_list,
    dss_name_list_conv,
    c="green",
    trace=False,
    excited=EXCITED,
    stim="Barostat",
    title = "convergent-excited-dss"
)

# Figure 5n (this returns colon pressures 10,35,65,80 avg trace for control) - black
global_heatmap(
    cntl_st_list,
    cntl_name_list_conv,
    c="black",
    trace=True,
    excited=EXCITED,
    stim="Barostat",
    title = "convergent-excited-cntl"
)

# Figure 5n (this returns colon pressures 10,35,65,80 avg trace for dss) - green
global_heatmap(
    dss_st_list,
    dss_name_list_conv,
    c="green",
    trace=True,
    excited=EXCITED,
    stim="Barostat",
    title = "convergent-excited-dss"
)

# Figure 5q cntl stroke average trace
global_heatmap(
    cntl_st_list,
    cntl_name_list_conv,
    c="black",
    trace=True,
    excited=EXCITED,
    stim="Stroke",
    title = "convergent-excited-cntl"
)

# Figure 5q dss stroke average trace
global_heatmap(
    dss_st_list,
    dss_name_list_conv,
    c="green",
    trace=True,
    excited=EXCITED,
    stim="Stroke",
    title = "convergent-excited-dss"
)


# Figure 5e cntl heatmap & Extended Data Figure 13e
global_heatmap(cntl_colon_only, cntl_name_list_colon, c="black", trace=False, excited=EXCITED, stim="Barostat", title="colon-only-cntl")
# Figure 5e dss heatmap Extended Data Figure 13e
global_heatmap(dss_colon_only, dss_name_list_colon, c="green", trace=False, excited=EXCITED, stim="Barostat", title= 'colon-only-dss')

# Figure 5f (this returns colon pressures 10,35,65,80 avg trace for control) - black
global_heatmap(cntl_colon_only, cntl_name_list_colon, c="black", trace=True, excited=EXCITED, stim="Barostat", title="colon-only-cntl")
# Figure 5f (this returns colon pressures 10,35,65,80 avg trace for dss) - green
global_heatmap(dss_colon_only, dss_name_list_colon, c="green", trace=True, excited=EXCITED, stim="Barostat", title= 'colon-only-dss')

# Extended Data Figure 13f (this returns colon pressures 10,35,65,80 avg trace for control) - black
global_heatmap(cntl_colon_only, cntl_name_list_colon, c="black", trace=True, excited=EXCITED, stim="Stroke", title="colon-only-cntl")
# Extended Data Figure 13df(this returns colon pressures 10,35,65,80 avg trace for dss) - green
global_heatmap(dss_colon_only, dss_name_list_colon, c="green", trace=True, excited=EXCITED, stim="Stroke", title= 'colon-only-dss')

# Figure 5i cntl heatmap & Extended Data Figure 13c
global_heatmap(cntl_skin_only, cntl_name_list_skin, c="black", trace=False, excited=EXCITED, stim="Stroke", title="skin-only-cntl")
# Figure 5i dss heatmap & Extended Data Figure 13c
global_heatmap(dss_skin_only, dss_name_list_skin, c="green", trace=False, excited=EXCITED, stim="Stroke", title="skin-only-dss")

# Figure 5i cntl skin trace during stroke for control - black
global_heatmap(cntl_skin_only, cntl_name_list_skin, c="black", trace=True, excited=EXCITED, stim="Stroke", title="skin-only-cntl")
# Figure 5i dss skin trace during stroke for barostat - green
global_heatmap(dss_skin_only, dss_name_list_skin, c="green", trace=True, excited=EXCITED, stim="Stroke", title="skin-only-dss")

# Extended Data Figure 13d cntl skin trace during stroke for control - black
global_heatmap(cntl_skin_only, cntl_name_list_skin, c="black", trace=True, excited=EXCITED, stim="Barostat", title="skin-only-cntl")
# Extended Data Figure 13d dss skin trace during stroke for barostat - green
global_heatmap(dss_skin_only, dss_name_list_skin, c="green", trace=True, excited=EXCITED, stim="Barostat", title="skin-only-dss")


# Extended Data Figure 13g (this returns colon and skin organized by colon) - control left
global_heatmap(
    cntl_st_list_i,
    cntl_name_list_conv_i,
    c="black",
    trace=False,
    excited=False,
    stim="Barostat",
    title = "convergent-inhibited-cntl"
)

# Extended Data Figure 13g (this returns colon and skin organized by colon) - DSS right
global_heatmap(
    dss_st_list_i,
    dss_name_list_conv_i,
    c="green",
    trace=False,
    excited=False,
    stim="Barostat",
    title = "convergent-inhibited-dss"
)

# Extended Data Figure 13h (this returns colon pressures 10,35,65,80 avg trace for control) - black
global_heatmap(
    cntl_st_list_i,
    cntl_name_list_conv_i,
    c="black",
    trace=True,
    excited=False,
    stim="Barostat",
    title = "convergent-inhibited-cntl"
)

# Extended Data Figure 13h (this returns colon pressures 10,35,65,80 avg trace for dss) - green
global_heatmap(
    dss_st_list_i,
    dss_name_list_conv_i,
    c="green",
    trace=True,
    excited=False,
    stim="Barostat",
    title = "convergent-inhibited-dss"
)

# Extended Data Figure 13k cntl stroke average trace
global_heatmap(
    cntl_st_list_i,
    cntl_name_list_conv_i,
    c="black",
    trace=True,
    excited=True, # stroke is still excited for traces even when baro is inhibited
    stim="Stroke",
    title = "convergent-inhibited-cntl"
)

# Extended Data Figure 13k dss stroke average trace
global_heatmap(
    dss_st_list_i,
    dss_name_list_conv_i,
    c="green",
    trace=True,
    excited=True, # stroke is still excited for traces even when baro is inhibited
    stim="Stroke",
    title = "convergent-inhibited-dss"
)


# %% average firing to calculate auc, mean, min, max - most quantitative figures comes from this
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

        value.get_raw_firing_rate([10, 500], [[0, 3], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-30, -1]])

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

        if max_mean_firing_rate.shape[0] > 1:
            animal_code.append(key)
            mean_max_mean_firing_rate = np.nanmean(max_mean_firing_rate, axis=0)
            final_max_firing.append(mean_max_mean_firing_rate)
            data_pts.append(max_mean_firing_rate.shape[0])
            data.append(max_mean_firing_rate)

        # if we decide to keep individual neurons. Not likely

        elif max_mean_firing_rate.shape[0] == 1:
            # inhibited neurons are on the order of 1-4/animal so can't exclude any
            # if EXCITED:
            #    continue
            mean_max_mean_firing_rate = max_mean_firing_rate[0]
            final_max_firing.append(mean_max_mean_firing_rate)
            data_pts.append(1)
            data.append(max_mean_firing_rate)

        # if we don't have 2 or more neurons (one in the case of the elif) then we need to skip this animal
        else:
            continue

        if stim == "Stroke":
            # get max values
            max_values = np.max(mean_firing_rate[:, :, :], axis=2)

            # calcium imaging from Ghitani et al. 2025--used 3.5-10% depending on expt
            # also Rocio Servin-Vences et al. 2025-used 5% as a measure of peak
            bins_above_five_percent_max = mean_firing_rate[:, 0, :] > (0.05 * max_values)

            percent_stim_above = np.sum(bins_above_five_percent_max, axis=1) / bins_above_five_percent_max.shape[1]
            percent_above.append(np.mean(percent_stim_above))
    # if len(percent_above) > 0:
    #   percent_above = np.concatenate(percent_above)

    final_data = np.vstack(data)
    return final_max_firing, final_data, data_pts, animal_code, percent_above


# %% colon data

# Figure 5g cntl auc
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, _ = average_firing(
    cntl_colon_only_st,
    mode="auc",
    stim="Barostat",
    latency_s=4,
)
# Figure 5g dss auc
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, _ = average_firing(
    dss_colon_only_st,
    mode="auc",
    stim="Barostat",
    latency_s=4,
)

# Figure 5h cntl max firing
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, _ = average_firing(
    cntl_colon_only_st,
    mode="max",
    stim="Barostat",
    latency_s=4,
)
# Figure 5h dss max firing
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, _ = average_firing(
    dss_colon_only_st,
    mode="max",
    stim="Barostat",
    latency_s=4,
)

# Figure 4k skin auc cntl
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, cntl_percent = average_firing(
    cntl_skin_only_st,
    mode="max",
    stim="Stroke",
    # latency_s=.5,
)
# Figure 4k skin auc dss
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, dss_percent = average_firing(
    dss_skin_only_st,
    mode="max",
    stim="Stroke",
    # latency_s=.5,
)

# %% for skin
# Figure 4l skin auc cntl
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, cntl_percent = average_firing(
    cntl_skin_only_st,
    mode="auc",
    stim="Stroke",
    # latency_s=.5,
)
# Figure 4l skin auc dss
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, dss_percent = average_firing(
    dss_skin_only_st,
    mode="auc",
    stim="Stroke",
    # latency_s=.5,
)



# %% convergent
# Figure 5o cntl auc colon
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, _ = average_firing(
    cntl_st_conv,
    mode="auc",
    stim="Barostat",
    latency_s=4,
)
# Figure 5o dss auc colon
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, _ = average_firing(
    dss_st_conv,
    mode="auc",
    stim="Barostat",
    latency_s=4,
)

# Figure 5p cntl max colon (also used for Figure 5t)
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, _ = average_firing(
    cntl_st_conv,
    mode="max",
    stim="Barostat",
    latency_s=4,
)
# Figure 5p dss max colon (also used for Figure 5t)
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, _ = average_firing(
    dss_st_conv,
    mode="max",
    stim="Barostat",
    latency_s=4,
)

# Figure 5r cntl auc stroke
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, _ = average_firing(
    cntl_st_conv,
    mode="auc",
    stim="Stroke",
    latency_s=4,
)
# Figure 5r dss auc stroke
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, _ = average_firing(
    dss_st_conv,
    mode="auc",
    stim="Stroke",
    latency_s=4,
)

# Extended Data Figure 13n cntl max stroke (also used for Figure 5t)
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, _ = average_firing(
    cntl_st_conv,
    mode="max",
    stim="Stroke",
    latency_s=4,
)
# Extended Data Figure 13n dss max stroke (also used for Figure 5t)
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, _ = average_firing(
    dss_st_conv,
    mode="max",
    stim="Stroke",
    latency_s=4,
)


# %% conv inhib supp firing

# Extended Data Figure 13i cntl data barostat auc
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, cntl_percent = average_firing(
    cntl_st_conv_i,
    mode="auc",
    stim="Barostat",
    # latency_s=.5,
)
# Extended Data Figure 13i dss data barostat auc
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, dss_percent = average_firing(
    dss_st_conv_i,
    mode="auc",
    stim="Barostat",
    # latency_s=.5,
)

# Extended Data Figure 13j cntl data barostat min (b/c negative)
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, cntl_percent = average_firing(
    cntl_st_conv_i,
    mode="min",
    stim="Barostat",
    # latency_s=.5,
)
# Extended Data Figure 13j dss data barostat min (b/c negative)
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, dss_percent = average_firing(
    dss_st_conv_i,
    mode="min",
    stim="Barostat",
    # latency_s=.5,
)

# Extended Data Figure 13l cntl data stroke max
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, cntl_percent = average_firing(
    cntl_st_conv_i,
    mode="max",
    stim="Stroke",
    # latency_s=.5,
)
# Extended Data Figure 13l dss data stroke max
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, dss_percent = average_firing(
    dss_st_conv_i,
    mode="max",
    stim="Stroke",
    # latency_s=.5,
)

# Extended Data Figure 13m cntl data stroke auc
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code, cntl_percent = average_firing(
    cntl_st_conv_i,
    mode="auc",
    stim="Stroke",
    # latency_s=.5,
)
# Extended Data Figure 13m dss data stroke auc
dss_firing, dss_neurons_pts, dss_neuron_n, dss_code, dss_percent = average_firing(
    dss_st_conv_i,
    mode="auc",
    stim="Stroke",
    # latency_s=.5,
)

# %% plot firing rate
# not used for paper but as an intermediate check for plotting in python
def plot_firing(
    firing,
    firing_dss,
    f_color="gray",
    dss_color="green",
    labels=["10mmHg", "35mmHg", "65mmHg", "80mmHg"],
    override_color=[],
    show_pts=True,
):
    import colorsys
    import matplotlib

    def scale_lightness(color, scale_l):
        rgb = matplotlib.colors.ColorConverter.to_rgb(color)
        # convert rgb to hls
        h, l, s = colorsys.rgb_to_hls(*rgb)
        # manipulate h, l, s values and return as rgb
        return colorsys.hls_to_rgb(h, min(1, l * scale_l), s=s)

    if len(labels) == 4:
        figsize = (20, 15)
    else:
        figsize = (5, 10)
    fig, ax = plt.subplots(figsize=figsize)

    assert len(firing[0]) == len(firing_dss[0]), f"{len(firing[0])} != {len(firing_dss[0])}"
    assert len(firing[0]) == len(labels), "labels dont match firing"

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
        colors = [
            scale_lightness(color, scale)
            for scale in [1.5 - (value * scale_increment) for value in range(stacked_data.shape[1])]
        ]
        x = np.asarray(range(1, final_pt, 2)) + start
        x_pts = np.concatenate([[pt] * stacked_data.shape[0] for pt in x])
        x_pts = [(pt + np.random.randn(1) * 0.05) for pt in x_pts]
        color_pts = np.concatenate([[pt] * stacked_data.shape[0] for pt in colors])

        return flattened_data, mean_data, sem, colors, x, x_pts, color_pts

    dss_data, dss_mean, dss_sem, dss_color, dss_x, dss_pts, dss_color_pts = prep_data(firing_dss, dss_color, 0.8)
    cntl_data, cntl_mean, cntl_sem, cntl_color, cntl_x, cntl_pts, cntl_color_pts = prep_data(firing, f_color)

    final_trial = np.concatenate(
        (
            dss_data,
            cntl_data,
        )
    )
    final_mean = np.concatenate((dss_mean, cntl_mean))
    final_sem = np.concatenate((dss_sem, cntl_sem))
    final_color = np.concatenate((dss_color, cntl_color))
    x = np.concatenate((dss_x, cntl_x))
    x_pts = np.concatenate((dss_pts, cntl_pts))
    if len(override_color) > 0:
        colors_pts = override_color
    else:
        colors_pts = np.concatenate((dss_color_pts, cntl_color_pts))

    ax.bar(x=x, height=final_mean, color=final_color, alpha=0.5),  # ecolor=['k','k','k','k','g','g','g','g'])
    for pos, y, error, color in zip(x, final_mean, final_sem, final_color):
        ax.errorbar(pos, y, error, capsize=25, color=color)
    if show_pts:
        ax.scatter(x=x_pts, y=final_trial, color=colors_pts, s=150, alpha=0.8)
    ax.set_xticks([y + 0.5 for y in range(1, final_pt, 2)], labels=labels)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    # ax.set_ylim(-.0000000000001, 0.0000000000001)
    plt.tight_layout()

    plt.figure(dpi=300)
    return dss_data, cntl_data


# barostat data is 4 trial groups whereas stroke is one
if len(dss_firing[0]) == 4:
    dss_pts, cntl_pts = plot_firing(
        cntl_firing,
        dss_firing,
        # override_color = override_color
        show_pts=True,
    )
else:
    dss_pts, cntl_pts = plot_firing(cntl_firing, dss_firing, labels=["Stroke"])

# %% get depth data
# only ZM recorded cntl vs DSS data so all recordings were at depth of 1100um. We all depths by 1100.


def get_depth_list(dss_name_list, dss_st_list, dss_data):
    depth_list = []
    for name, st in zip(dss_name_list, dss_st_list):
        analyzer = dss_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        depths = sub_analyzer.get_extension("unit_locations").get_data()[:, 1] - 1100 # monopolar triangulation
        if len(depths) == 0:
            continue
        depth_list.append(depths)

    spike_list = []
    weights = []
    for name, st in zip(dss_name_list, dss_st_list):
        analyzer = dss_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        depths = sub_analyzer.get_extension("spike_locations").get_data()["y"] - 1100 # for spikes is COM
        if len(depths) == 0:
            continue
        total_spikes = len(depths)
        weights.append(total_spikes)
        spike_list.append(depths)
    return depth_list, weights, spike_list


# %% get depth data
dss_depth_list, dss_weights_list, dss_spike_list = get_depth_list(dss_name_list_conv, dss_st_list, dss_data)
cntl_depth_list, cntl_weights_list, cntl_spike_list = get_depth_list(cntl_name_list_conv, cntl_st_list, cntl_data)

dss_depth_list_i, dss_weights_list_i, dss_spike_list_i = get_depth_list(dss_name_list_conv_i, dss_st_list_i, dss_data)
cntl_depth_list_i, cntl_weights_list_i, cntl_spike_list_i = get_depth_list(
    cntl_name_list_conv_i, cntl_st_list_i, cntl_data
)

# %% other ways to cut up data but only for checking different slices of the data. Not
# used for the paper
depth_dict = {"Control": cntl_depth_list, "DSS": dss_depth_list}
spike_dict = {"Control": cntl_spike_list, "DSS": dss_spike_list}
weight_dict = {"Control": cntl_weights_list, "DSS": cntl_weights_list}


dss_depth_list_skin, dss_weights_list_skin, dss_spike_list_skin = get_depth_list(
    dss_name_list_skin, dss_skin_only, dss_data
)
cntl_depth_list_skin, cntl_weights_list_skin, cntl_spike_list_skin = get_depth_list(
    cntl_name_list_skin, cntl_skin_only, cntl_data
)


depth_dict_skin = {"Control": cntl_depth_list_skin, "DSS": dss_depth_list_skin}
spike_dict_skin = {"Control": cntl_spike_list_skin, "DSS": dss_spike_list_skin}
weight_dict_skin = {"Control": cntl_weights_list_skin, "DSS": cntl_weights_list_skin}

dss_depth_list_colon, dss_weights_list_colon, dss_spike_list_colon = get_depth_list(
    dss_name_list_colon, dss_colon_only, dss_data
)
cntl_depth_list_colon, cntl_weights_list_colon, cntl_spike_list_colon = get_depth_list(
    cntl_name_list_colon, cntl_colon_only, cntl_data
)


depth_dict_colon = {"Control": cntl_depth_list_colon, "DSS": dss_depth_list_colon}
spike_dict_colon = {"Control": cntl_spike_list_colon, "DSS": dss_spike_list_colon}
weight_dict_colon = {"Control": cntl_weights_list_colon, "DSS": dss_weights_list_colon}

# %% collect all values for control vs dss (used for Figure 5a/d)
depth_dict_colon = {
    "Control": cntl_depth_list_colon + cntl_depth_list_skin + cntl_depth_list + cntl_depth_list_i,
    "DSS": dss_depth_list_colon + dss_depth_list_skin + dss_depth_list + dss_depth_list_i,
}
spike_dict_colon = {
    "Control": cntl_spike_list_colon + cntl_spike_list_skin + cntl_spike_list + cntl_spike_list_i,
    "DSS": dss_spike_list_colon + dss_spike_list_skin + dss_spike_list + dss_spike_list_i,
}
weight_dict_colon = {
    "Control": cntl_weights_list_colon + cntl_weights_list_skin + cntl_weights_list + cntl_weights_list_i,
    "DSS": dss_weights_list_colon + dss_weights_list_skin + dss_weights_list + dss_weights_list_i,
}


# %% plot depths 
# Figure 5a
def plot_depth(depths, spikes, total_spikes=None, color_list=["green", "gray", "blue"], bin_size_um=25, stats=False):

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
    if stats:
        print(permutation_test(value_list, statistic).pvalue)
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
        print(ks_2samp(spikes_list[0], spikes_list[1]).pvalue)

    data = pd.DataFrame(
        {
            "spikes": np.concatenate(spikes_list),
            "weights": np.concatenate(weights_list),
            "names": np.concatenate(names_list),
        }
    )

    sns.kdeplot(
        data,
        y="spikes",
        hue="names",
        palette=color_list,
        weights="weights",
        fill=True,
        ax=ax_histy,
        alpha=0.50,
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


# %% plot current data
# Figure 5a
plot_depth(
    depth_dict,
    spike_dict,
    weight_dict,
    bin_size_um=25,
    color_list=["gray", "green"],
)

plot_depth(
    depth_dict_skin,
    spike_dict_skin,
    weight_dict_skin,
    bin_size_um=25,
    color_list=["gray", "green"],
)

plot_depth(
    depth_dict_colon,
    spike_dict_colon,
    weight_dict_colon,
    bin_size_um=25,
    color_list=["gray", "green"],
)


# %% plot spike density
# Figure 5d
def plot_depth_kdeonly(
    depths, spikes, total_spikes=None, color_list=["green", "gray", "blue"], bin_size_um=25, stats=False
):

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
        data, y="spikes", hue="names", palette=["black", "green"], weights="weights", fill=False, ax=ax, alpha=1
    )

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
    fig.savefig("dss_spikes_conv_only.eps", format="eps", dpi=300)
    plt.show()


plot_depth_kdeonly(
    depth_dict_colon,
    spike_dict_colon,
    weight_dict_colon,
    bin_size_um=25,
    color_list=["black", "silver"],
    stats=False,
)


# %% get corr
# for figure 5s
# see underlying code in SpikeAnalysis.trial_correlation, this is just a wrapper to ensure all datasets are
# being analyzed the same way
def get_corrs(st_list, animal=False, recompute=False):
    colon_list = []
    skin_list = []
    for st in st_list:
        if recompute or not hasattr(st, "correlations"):
            st.get_raw_psth([[-5, 5], [-30, 30]])
            st.get_raw_firing_rate([20, 100], [[-1, 2], [-1, 25]], "bsl-subtracted", [[-1, -0.1], [-30, -1]])
            st.trial_correlation(window=[[0, 1], [4, 16]], time_bin_ms=[100, 1000], dataset="raw", method="pearson")
        if animal:
            colon_list.append(np.squeeze(np.nanmean(st.correlations["Barostat"][:, 3])))
            skin_list.append(np.squeeze(np.nanmean(st.correlations["Stroke"])))
        else:
            colon_list.append(np.squeeze(st.correlations["Barostat"]))
            skin_list.append(np.squeeze(st.correlations["Stroke"]))
    return colon_list, skin_list


conv_dss_colon_list, conv_dss_skin_list = get_corrs(dss_st_list, True, True) # animal level, recompute force recalculate for iterating
conv_cntl_colon_list, conv_cntl_skin_list = get_corrs(cntl_st_list, True, True)

# Data for Figure 5s
conv_dss_corr_dict = {"Colon": conv_dss_colon_list, "Skin": conv_dss_skin_list}
conv_cntl_corr_dict = {"Colon": conv_cntl_colon_list, "Skin": conv_cntl_skin_list}


# %% prevalences

# Figure 5b, we need to count the prevalences of responsive neurons only across all possibilities
# Figure 5c, as we iterate through all possible neuron types we print out the inhibited neurons


from matplotlib_venn import venn2, venn2_circles


def calculate_conv_prevalence(
    dss_st_list,
    dss_name_list_conv,
    dss_name_list_colon,
    dss_colon_only,
    dss_name_list_skin,
    dss_skin_only,
    st_list_i=None,
    st_list_name_i=[],
):

    colon_neurons = 0
    skin_neurons = 0
    conv_neurons = 0
    conv_neurons_i = 0
    colon_list = []
    skin_list = []
    conv_list = []
    conv_list_i = []

    conv_list_name = list(
        set(dss_name_list_conv) | set(st_list_name_i) | set(dss_name_list_colon) | set(dss_name_list_skin)
    )
    for st_index in range(len(conv_list_name)):
        # conv_st = dss_st_list[st_index]

        current_name = conv_list_name[st_index]
        current_conv_neurons = 0
        current_conv_neurons_i = 0
        try:
            conv_e_index = dss_name_list_conv.index(current_name)
            conv_st = dss_st_list[conv_e_index]
            current_conv_neurons = len(conv_st.cluster_ids)
        except ValueError:
            pass

        if st_list_i is not None:
            try:
                conv_i_index = st_list_name_i.index(current_name)
                conv_st_i = st_list_i[conv_i_index]
                current_conv_neurons_i = len(conv_st_i.cluster_ids)
            except ValueError:
                pass

        try:
            colon_index = dss_name_list_colon.index(current_name)

        except ValueError:
            colon_index = None
            # print(f"skipped {current_name} colon")
        try:
            skin_index = dss_name_list_skin.index(current_name)

        except ValueError:
            skin_index = None
            # print(f"skipped {current_name} skin")

        if skin_index is not None:
            skin_st = dss_skin_only[skin_index]
            current_skin_neurons = len(skin_st.cluster_ids)
        else:
            current_skin_neurons = 0
        if colon_index is not None:
            colon_st = dss_colon_only[colon_index]
            current_colon_neurons = len(colon_st.cluster_ids)
        else:
            current_colon_neurons = 0

        if current_skin_neurons + current_colon_neurons + current_conv_neurons > 0:
            skin_neurons += current_skin_neurons
            colon_neurons += current_colon_neurons
            conv_neurons += current_conv_neurons
            conv_neurons_i += current_conv_neurons_i
            conv_list.append(current_conv_neurons)
            conv_list_i.append(current_conv_neurons_i)
            skin_list.append(current_skin_neurons)
            colon_list.append(current_colon_neurons)

    print("+" * 25)
    print(f"{colon_neurons=}")
    print(f"{skin_neurons=}")
    print(f"{conv_neurons=}")
    print(f"{conv_neurons_i=}")

    return {
        "colon": colon_neurons,
        "skin": skin_neurons,
        "convergent": conv_neurons,
        "conv_i": conv_neurons_i,
    }, np.vstack([skin_list, colon_list, conv_list, conv_list_i])


dss_prev, dss_prev_animal = calculate_conv_prevalence(
    dss_st_list,
    dss_name_list_conv,
    dss_name_list_colon,
    dss_colon_only,
    dss_name_list_skin,
    dss_skin_only,
    dss_st_list_i,
    dss_name_list_conv_i,
)
cntl_prev, cntl_prev_animal = calculate_conv_prevalence(
    cntl_st_list,
    cntl_name_list_conv,
    cntl_name_list_colon,
    cntl_colon_only,
    cntl_name_list_skin,
    cntl_skin_only,
    cntl_st_list_i,
    cntl_name_list_conv_i,
)
# %% plot prevalence
# Figure 5b dss
fig, ax = plt.subplots(figsize=(20, 20))
venn2(
    subsets=(dss_prev["colon"], dss_prev["skin"], dss_prev["convergent"] + dss_prev["conv_i"]),
    # linewidth=5,
    ax=ax,
)

plt.figure(dpi=300)
fig.savefig("dss_venn_n.eps", format="eps")
# %% plot cntl prevalence Figure 5b
fig, ax = plt.subplots(figsize=(20, 20))

venn2(
    subsets=(cntl_prev["colon"], cntl_prev["skin"], cntl_prev["convergent"] + cntl_prev["conv_i"]),
    # linewidth=5,
    ax=ax,
)

plt.figure(dpi=300)
fig.savefig("cntl_venn_n.eps", format="eps")


