"""

This code is for the analysis of control in vivo datasets along with associated
supplemental figures. This is Figure 2 and Extended Data Figure xxx. This root structure
is similar amongst figures 2,4, and 5 with appropriate adaptations within functions to account
for differences in stimulus types and lengths. 
"""

# %% set up the analysis with imports spikeinterface and spikeanalysis
import spikeinterface.sw as si
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import spikeanalysis as sa
import pandas as pd
import seaborn as sns
from scipy.stats import permutation_test, ks_2samp
from matplotlib_venn import venn2, venn2_circles

# set multiprocessing for spikeinterface
job_kwargs = dict(n_jobs=7)
si.set_global_job_kwargs(**job_kwargs)


# %% util functions for later in the code

# for permutation testings
def statistic(x, y, axis):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


# util function to convert the list to a dict
# this is because some of my functions take a dict and some take a list
def isi_csa_dict(st_list, st_name):
    return {k: v for k, v in zip(st_name, st_list)}


# %% collect the spikeinterface objects (sorting_analzyers) from their folders

analysis_path = Path(r"folder path here")
folders = [folder for folder in analysis_path.glob("*") if folder.is_dir()]


def get_data(folders: list):

    data_dict = {}
    for folder in folders:

        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        data_dict[data_name] = {}

        for sub_folder in folder.glob("*"):
            if sub_folder.is_dir() and 'no_dup' not in str(sub_folder):

                analyzer = si.load_sorting_analyzer(sub_folder)
            elif sub_folder.is_dir():
                try:
                    # we want to check the units that don't pass qc so call it "bad analyzer"
                    # we do this for a supplemental figure comparing low-QC units vs high-QC units
                    # vs responsive units (which are already classified as good/high-QC)
                    bad_analyzer = si.load_sorting_analyzer(sub_folder)
                except:
                    bad_analyzer = None

        data_dict[data_name]["sorting"] = analyzer.sorting
        data_dict[data_name]["analyzer"] = analyzer
        data_dict[data_name]['bad_unit'] = bad_analyzer # not evil just low-QC

    return data_dict

cntl_data = get_data(folders)


# %% get stimulus data (from a StimulusData object from spikeanalysis code)

# make sure to have the same folder structure as the spikeinterface objects to ensure proper loading
# and file coordination.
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

cntl_stim = get_stimulus(folders)


# %% create the spikeanalysis objects for further analysis

# general structure requires fusing the stimulus data (event times of stimuli) with the spikeinterface spiking data
# This just keeps things organized for later
def get_st(stim_dict: dict, data_dict: dict):

    st_dict = {}

    for key, value in data_dict.items():
        print(key)

        stim = stim_dict[key]

        st = sa.SpikeAnalysis()
        st.set_stimulus_data(stim)
        st.set_spike_data_si(value["sorting"])

        st_dict[key] = st

    return st_dict

cntl_st = get_st(cntl_stim, cntl_data, z_params=None)


# %% define the isi curation + firing rate

def isi_csa(st_dict, curate_args=dict(any=False, stims=["Colon-Opto", "Skin-Opto"]), excited=True, target="colon"):
    """
    Takes in dict of st's and curate_args kwargs (what would go into a CuratedSpikeAnalysis.curate_isi() function)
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
        # to understand this a user should read the CuratedSpikeAnalysis object where the function resides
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
            max_min_bool = np.logical_or(max_min_bool, eighty_bool)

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
            # look for naughty neurons and then flip to find good neurons
            opposite_mask = np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, 1:, :]), axis=2) > 0, axis=1) >= 1
            mask = np.logical_and(mask, ~opposite_mask) # ~ logical negator to get the opposite
            final_mask = np.logical_and(max_min_bool, mask)
            csa.cluster_ids = csa.cluster_ids[final_mask]
        # if we curate away our neurons the code will fail so do an intermediate check and skip this dataset if curation fails
        if len(csa.cluster_ids) == 0:
            continue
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
            elif baro and target == "colon-opposite":
                mask = np.nansum((-1 * comp * func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0, axis=1) >= 1
            csa.cluster_ids = csa.cluster_ids[mask]
        print("final count: ", len(csa.cluster_ids))
        # if we curate away our neurons we now need to skip the animal from being appended to data
        if len(csa.cluster_ids) == 0:
            continue
        csa_list.append(csa)
        name_list.append(name)
    return csa_list, name_list


# %% split for convergence vs single stim

# we create a bunch of different versions of the dataset based on different curation parameters
# to get convergence, colon only, and skin only, as well as colon-inhibited. My naming leaves a litte
# something to be desired, but to simplify
# cntl_st_list = convergent neurons
# cntl_colon_only = colon responsive only neurons
# cntl_skin_only = skin responsive only neurons
# cntL_st_list_i = convergent neurons which are colon inhibited
cntl_st_list, cntl_name_list_conv = isi_csa(cntl_st, curate_args=dict(any=False), excited=True)
cntl_colon_only, cntl_name_list_colon = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Barostat"]), excited=True
)
cntl_skin_only, cntl_name_list_skin = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Stroke"]), excited=True
)
cntl_st_list_i, cntl_name_list_conv_i = isi_csa(
    cntl_st, curate_args=dict(any=False), excited=False, target="colon-double"
)

# make dict versions too
cntl_st_conv = isi_csa_dict(cntl_st_list, cntl_name_list_conv)
cntl_skin_only_st = isi_csa_dict(cntl_skin_only, cntl_name_list_skin)
cntl_colon_only_st = isi_csa_dict(cntl_colon_only, cntl_name_list_colon)
cntl_st_conv_i = isi_csa_dict(cntl_st_list_i, cntl_name_list_conv_i)

# %% define global heatmap function
# I describe this in many places in the code, but the general idea is to fuse datasets
# together and ensure all data is analyzed with the same parameters. So really this is just
# simple wrapper. To see the internals look inside the SpikePlotter.plot_raw_firing function.

def global_heatmap(st_list, name_list, c, trace=False, excited=True, stim="Barostat"):
    """this function takes in a list of spikeanalysis and either creates a heatmap (trace=False) or
    an average trace (trace=True), to help with scaling we use the excited argument and stim argument
    these arguments don't change the data generation but just change the way the data is displayed"""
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

    if stim == "Barostat":
        figsize1 = (100, 60)
        figsize2 = (30, 60)
        ylim = 10 if excited else 1
    else:
        figsize1 = (30, 60)
        figsize2 = (100, 60)
        ylim = 40 if excited else 20
    if not trace:
        indices = plotter.plot_raw_firing(
            figsize=figsize1,
            plot_kwargs=dict(cmap="vlag",fontname='Arial', fontsize=40, save=True, format='eps', title='colon-only-colon'),
            bar=bar,
            show_stim=False,
            indices=True,
        )
        plotter.plot_raw_firing(
            figsize=figsize2,
            sorting_index=list(func(list(indices[stim]))),
            plot_kwargs=dict(cmap="vlag", fontname='Arial', fontsize=80, save=True, format='eps', title='colon-only-skin'),
            bar=bar,
            show_stim=False,
        )
        if not excited and stim == "Barostat":
            plotter.plot_raw_firing(
                figsize=figsize1,
                sorting_index=list(func(list(indices[stim]))),
                plot_kwargs=dict(cmap="vlag", fontname='Arial', fontsize=20, save=True, format='eps', title='conv_inh_colo'),
                bar=bar,
                show_stim=False,
            )
    else:
        plotter.plot_response_trace("raw", 
                                    by_trialgroup=True, 
                                    show_stim=False,
                                    sem=True, 
                                    plot_kwargs=dict(ylim=(ymin, ylim), save=True, format='eps', title='conv-inhib-b'), 
                                    colors=c,)


# %% plot the heat maps


# heatmaps
# Figure 2f
global_heatmap(cntl_colon_only, cntl_name_list_colon, "black", False, True, "Barostat")  
# Figure 2l
global_heatmap(cntl_skin_only, cntl_name_list_skin, "black", False, True, "Stroke")
# Figure 2r
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", False, True, "Barostat")  
# Extended Data Figure 7d
global_heatmap(cntl_st_list_i, cntl_name_list_conv_i, "black", False, False, "Barostat")


## average traces
# Figure 2h 80mmHg
global_heatmap(cntl_colon_only, cntl_name_list_colon, "black", True, True, "Barostat")  
# Figure 2h stroke
global_heatmap(cntl_colon_only, cntl_name_list_colon, "black", True, True, "Stroke")  

# Figure 2n 80mmHg
global_heatmap(cntl_skin_only, cntl_name_list_skin, "black", True, True, "Barostat")
# Figure 2n Stroke
global_heatmap(cntl_skin_only, cntl_name_list_skin, "black", True, True, "Stroke")

# Figure 2t 80mmHg
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", True, True, "Barostat") 
# Figure 2t stroke
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", True, True, "Stroke")  

# Extended Data Figure 7f 80mmHg
global_heatmap(cntl_st_list_i, cntl_name_list_conv_i, "black", True, False, "Barostat")
# Extended Data Figure 7f stroke
global_heatmap(cntl_st_list_i, cntl_name_list_conv_i, "black", True, False, "Stroke")

# %% prevalence counter function
# Figure 2d


# originally figured this out working on a dss dataset so poorly named arguments, but it does at least
# prevent me from shadowing my cntl named variables.
# this has a bunch of logic to prevent doublecounting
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

    conv_list_name = list(set(dss_name_list_conv) | set(st_list_name_i))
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

        if skin_index is not None and colon_index is not None:
            skin_st = dss_skin_only[skin_index]
            current_skin_neurons = len(skin_st.cluster_ids)

            colon_st = dss_colon_only[colon_index]
            current_colon_neurons = len(colon_st.cluster_ids)

        else:
            current_skin_neurons = 0
            current_colon_neurons = 0

        if current_skin_neurons + current_colon_neurons + current_conv_neurons > 1:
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


# %% plot the prevance Figure 2d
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

fig, ax = plt.subplots(
    figsize=(10, 10),
)
v = venn2(
    (cntl_prev["colon"], 295, cntl_prev["convergent"]+cntl_prev['conv_i']),
    set_labels=("Colon-only", "Skin-only", "Convergent"),
    set_colors=("black", "white"),
    alpha=0.7,
    ax=ax,
)
c = venn2_circles((cntl_prev["colon"], 295, cntl_prev["convergent"]+cntl_prev['conv_i']),
      linestyle='-',   
      linewidth=5,
      ax=ax
     )
for label in v.subset_labels:
    label.set_text("")
for label in v.set_labels:
    label.set_text("")
    
plt.figure(dpi=300)
fig.savefig("cntl_venn.eps", format='eps')


# %% scratchwork for prevalence-> not used for paper
colon_per = cntl_prev_animal[1] / cntl_prev_animal.sum(0)
conv_per = cntl_prev_animal[2] / cntl_prev_animal.sum(0)
skin_per = cntl_prev_animal[0] / cntl_prev_animal.sum(0)
x = np.concatenate([len(colon_per) * [i] for i in range(2)])
prev_data = np.vstack(
    (
        colon_per,
        conv_per,
    )
)
final_prev_data = [prev_data[:, i] for i in range(prev_data.shape[1])]
for pts in final_prev_data:
    plt.scatter([0, 1], pts)
    plt.plot(pts)


# %% calculate firing rates
def average_firing(st_dict, mode="auc", stim="Barostat", latency_s=np.inf):

    """function for calculating firing rate for a subset of neurons returned per neuron and per animal
    st_dict: dict
        the data
    mode: Literal['auc' | 'mean' | 'min' | 'max']
        what operation to do to the data. Self-evident implemented with np functions that ignore nans to work
        with any z-scored data
    stim: str
        the stim to caculate on
    latency_s = np.inf
        no longer used"""
    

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

    for key, value in st_dict.items():
        # values are based on my experimental setup for barostat and skin stroke
        value.get_raw_psth([-30, 30])

        value.get_raw_firing_rate([10, 500], [[0, 1], [2, 20]], "bsl-subtracted", [[-1.5, -0.1], [-30, -1]])

        mean_firing_rate = value.mean_firing_rate[stim] # returns the firing rate matrix for a stim (neuron x trial x time)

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

         # if we decide to keep individual neurons
        elif max_mean_firing_rate.shape[0] == 1:
             mean_max_mean_firing_rate = max_mean_firing_rate[0]
             final_max_firing.append(mean_max_mean_firing_rate)
             data_pts.append(1)
             data.append(max_mean_firing_rate)

        # if we don't have 2 or more neurons (one in the case of the elif) then we need to skip this animal
        else:
            continue

    final_data = np.vstack(data)
    return final_max_firing, final_data, data_pts, animal_code


# %% colon data - colon only
# Figure 2i
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_colon_only_st,
    mode="auc",
    stim="Barostat",
    #latency_s=4,
)

# Figure 2j
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_colon_only_st,
    mode="mean",
    stim="Stroke",
    #latency_s=4,
)
# %% colon data - skin only

# Figure 2o
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_skin_only_st,
    mode="auc",
    stim="Barostat",
    #latency_s=4,
)
# Figure 2p
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_skin_only_st,
    mode="mean",
    stim="Stroke",
    #latency_s=4,
)

# %% convergent
# Figure 2u
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_st_conv,
    mode="auc",
    stim="Barostat",
    #latency_s=4,
)
# Figure 2v
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_st_conv,
    mode="mean",
    stim="Stroke",
    # latency_s=.5,
)


# %% plot firing rates

# convenience function for me to visualize firing rating for stroke and colon
# not used for manuscript rather the points were transferred to Prism
def plot_max_firing(
    firing,
    f_color="gray",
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

    if len(firing[0]) == 4:
        figsize = (30, 20)
    else:
        figsize = (5, 10)
    fig, ax = plt.subplots(figsize=figsize)

    assert len(firing[0]) == len(labels)

    final_pt = len(firing[0]) * 1 if len(firing[0]) > 1 else 1

    def prep_data(firing_data, color, start=0):

        stacked_data = np.vstack(firing_data)

        if stacked_data.shape[1] > 1:
            final_pt = 1 * stacked_data.shape[1]
        else:
            final_pt = 1
        flattened_data = stacked_data.flatten(order="F")
        mean_data = np.nanmean(stacked_data, axis=0)
        sem = np.nanstd(stacked_data, axis=0) / np.sqrt(stacked_data.shape[0])
        scale_increment = 1.5 / stacked_data.shape[1]
        colors = [
            scale_lightness(color, scale)
            for scale in [1.5 - (value * scale_increment) for value in range(stacked_data.shape[1])]
        ]
        x = np.asarray(range(1, final_pt + 1, 1)) + start
        x_pts = np.concatenate([[pt] * stacked_data.shape[0] for pt in x])
        x_pts = [(pt + np.random.randn(1) * 0.05) for pt in x_pts]
        color_pts = np.concatenate([[pt] * stacked_data.shape[0] for pt in colors])

        return flattened_data, mean_data, sem, colors, x, x_pts, color_pts

    cntl_data, cntl_mean, cntl_sem, cntl_color, cntl_x, cntl_pts, cntl_color_pts = prep_data(firing, f_color)

    final_trial = np.array(
        cntl_data,
    )
    final_mean = np.array(cntl_mean)
    final_sem = np.array(cntl_sem)
    final_color = np.array(cntl_color)
    x = np.array(cntl_x)
    x_pts = np.array(cntl_pts)
    if len(override_color) > 0:
        colors_pts = override_color
    else:
        colors_pts = np.array(cntl_color_pts)

    ax.bar(x=x, height=final_mean, color=final_color, alpha=0.5),  # ecolor=['k','k','k','k','g','g','g','g'])
    for pos, y, error, color in zip(x, final_mean, final_sem, final_color):
        ax.errorbar(pos, y, error, capsize=25, color=color)
    if show_pts:
        ax.scatter(x=x_pts, y=final_trial, color=colors_pts, s=150, alpha=0.8)
    ax.set_xticks([y for y in range(1, final_pt + 1, 1)], labels=labels)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    # plt.ylim((0,300))
    # ax.set_ylim(-.0000000000001, 0.0000000000001)
    plt.tight_layout()

    plt.figure(dpi=300)
    return cntl_data


if len(cntl_firing[0]) == 4:
    cntl_pts = plot_max_firing(
        cntl_firing,
        show_pts=True,
    )
else:
    cntl_pts = plot_max_firing(cntl_firing, labels=["Stroke"])





# %% determine depth and laterality of data
# Figure 2b,e; Extended Data Figure 7a,b

# first we have this helper function to get the file split from a spikeinterface json file
import json
def return_file_split(d):
    data_list = d['kwargs']['recording']['kwargs']['recording']['kwargs']['parent_recording']['kwargs']['file_path'].split('_')
    data_list = data_list[1:]
    data_list = data_list[:-1]
    return data_list

# this determines who did the analysis CK vs ZM and based on that gets the appropriate depth and laterality corrections
def get_depth_and_lat(analyzer):
    
    files = [folder for folder in analyzer.folder.glob('*') if folder.is_file()]
    ck = False
    for file in files:
        if 'ck_note' in file.stem:
            ck = True
            rec_file = file
            break
    if ck:
        ck_df = pd.read_csv(str(rec_file), header=1) # ck added extra supplemental file to determine depth correction and cord side
        depth = ck_df['depth']
        laterality = ck_df['laterality']
    else: # ZM included that info in the file name so collect that info from the file name
        for file in files:
            if 'recording' in file.stem:
                rec_file = file
        with open(str(rec_file), 'r') as fp:
            rec_json = json.load(fp)
            file_data = return_file_split(rec_json)
            for data in file_data:
                if 'left' in data:
                    laterality = 'left'
                elif 'right' in data:
                    laterality= 'right'
        depth = 1100 # all of ZMs recordings were set to exactly 1100 on the micromanipulator
        return depth, laterality


def convert_laterality(lats, laterality):
    
    # we will call final med -1 and final lat 1
    # first we need to figure out right or left of the cord. to keep orientation below correct I will say "right" of
    # cord is standard and left needs to be flipped
    
    if laterality == 'right': 
        lat_conversion = 1
    elif laterality == 'left':
        lat_conversion = -1
    else:
        raise ValueError() # shouldn't happen so error if it does

    new_lats = []
    for lat in lats:
        # now we need to get the two probes in the probe group to have similar numbers. Each probe has values that range
        # from -27.5 to 257.5 values but since neurons can be viewed farther away we will allow an extra range of 100
        if lat < (257.5 + 100): # this is first probe of probe group
            lat = lat - 0
            shank_conversion = 1
        else:
            lat = lat - 650 # this converts the 2nd probegroup to group one numbers (650 was an offset we set)
            shank_conversion = -1 # but the other shank is flipped orientation

        if lat < (7.5 + 100): # this is only the first shank of a set
            new_lat = -1 # first shank on the right should be medial
        else: # this the second shank of a set
            new_lat = 1
        
        new_lat = lat_conversion * shank_conversion * new_lat

        if new_lat == 1:
            new_lat = 'lateral'
        else:
            new_lat = 'medial'
            
        new_lats.append(new_lat)
    new_lats = np.array(new_lats)
    return new_lats
    

def get_depth_list(dss_name_list, dss_st_list, dss_data):
    depth_list = []
    lat_list = []
    for name, st in zip(dss_name_list, dss_st_list):
        analyzer = dss_data[name]["analyzer"]
        depth, laterality = get_depth_and_lat(analyzer)
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        locs = sub_analyzer.get_extension("unit_locations").get_data() # spikeinterface calculates the locations for us
        depths = locs[:, 1] - depth # correct depth for "true depth"
        lats = locs[:, 0] # laterality is uncorrected here, but must be corrected for the side of the cord
        lats = convert_laterality(lats, laterality)
        if len(depths) == 0: # if a dataset doesn't have neurons skip it
            continue
        depth_list.append(depths)
        lat_list.append(lats)
    # repeat for the spike datas and weights will be number of spikes so we can correct on a per animal basis
    spike_list = []
    weights = []
    for name, st in zip(dss_name_list, dss_st_list):
        analyzer = dss_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        depths = sub_analyzer.get_extension("spike_locations").get_data()["y"] - depth # SI also gives us spike depths COM and we correct
        if len(depths) == 0:
            continue
        total_spikes = len(depths)
        weights.append(total_spikes)
        spike_list.append(depths)
    return depth_list, weights, spike_list, lat_list

#%% calculate the different versions of depths and laterality

cntl_depth_list, cntl_weights_list, cntl_spike_list, cntl_lat_list = get_depth_list(cntl_name_list_conv, cntl_st_list, cntl_data)
cntl_depth_list_skin, cntl_weights_list_skin, cntl_spike_list_skin, cntl_lat_list_skin = get_depth_list(
    cntl_name_list_skin, cntl_skin_only, cntl_data
)
cntl_depth_list_colon, cntl_weights_list_colon, cntl_spike_list_colon, cntl_lat_list_colon = get_depth_list(
    cntl_name_list_colon, cntl_colon_only, cntl_data
)
cntl_depth_list_i, cntl_weights_list_i, cntl_spike_list_i, cntl_lat_list_i= get_depth_list(
    cntl_name_list_conv_i, cntl_st_list_i, cntl_data
)

# organize into dictionaries two options either here where we look at all colon vs all skin (which can overlap)
# Figure 2b
depth_dict = {
    "colon": cntl_depth_list_colon + cntl_depth_list + cntl_depth_list_i,
    "skin": cntl_depth_list_skin + cntl_depth_list + cntl_depth_list_i,
}
spike_dict = {
    "colon": cntl_spike_list_colon + cntl_spike_list + cntl_spike_list_i,
    "skin": cntl_spike_list_skin + cntl_spike_list + cntl_spike_list_i,
}
weight_dict = {
    "colon": cntl_weights_list_colon + cntl_weights_list + cntl_weights_list_i,
    "skin": cntl_weights_list_skin + cntl_weights_list + cntl_weights_list_i,
}

# or organize data such that each category is mutuallly exclusive
# Figure 2e
depth_dict = {"colon": cntl_depth_list_colon, "convergent": cntl_depth_list, "skin": cntl_depth_list_skin}
spike_dict = {"colon": cntl_spike_list_colon, "convergent": cntl_spike_list, "skin": cntl_spike_list_skin}
weight_dict = {"colon": cntl_weights_list_colon, "convergent": cntl_weights_list, "skin": cntl_weights_list_skin}


#%% To count number of lateral and medial neurons 
# Extended Data Figure 7b,c

# helper function to unwrap nested arrays
def _unwrap(nested_list):    
    return [unit for sub_list in nested_list for unit in sub_list]

# for counting it's easier in a dataframe so take lists and put into dfs
def make_df(name_list, depth_list, lat_list, current_type):
    
    import pandas as pd
    n_list = []
    type_list = []
    for name, depth, lat in zip(name_list, depth_list, lat_list): # keep data organized together
        assert len(depth)==len(lat)
        repeat_name = [name] * len(depth)
        repeat_type = [current_type] * len(depth)
        n_list.append(repeat_name)
        type_list.append(repeat_type)

    data = {"Animal": _unwrap(n_list), "Type": _unwrap(type_list), "Depth": _unwrap(depth_list), "Laterality": _unwrap(lat_list)}
    df = pd.DataFrame(data=data)
    return df

# helper function-- syntatic sugar for concatenating
def merge_df(*dfs):
    
    return pd.concat(dfs)

conv_df = make_df(cntl_name_list_conv, cntl_depth_list, cntl_lat_list, "Convergent_Excited")
skin_df = make_df(cntl_name_list_skin, cntl_depth_list_skin, cntl_lat_list_skin, "Skin")
colon_df = make_df(cntl_name_list_colon, cntl_depth_list_colon, cntl_lat_list_colon, "Colon")
conv_df_i = make_df(cntl_name_list_conv_i, cntl_depth_list_i, cntl_lat_list_i, "Convergent_Inhibited")

merged_df = merge_df(conv_df, colon_df, skin_df, conv_df_i)


#%% count lat or medial
# Extended Data Figure 7b
def lat_med_depth(cntl_lat_list, cntl_depth_list):
    lat_depth = []
    med_depth = []
    med_count = []
    lat_count = []
    for i, lat in enumerate(cntl_lat_list):
        depth = cntl_depth_list[i]
        sub_lat_count =0
        sub_med_count = 0
        
        for sub_lat, sub_depth in zip(lat, depth):
            
            if sub_lat== 'lateral':
                sub_lat_count += 1
                lat_depth.append(sub_depth)
                
            else:
                med_depth.append(sub_depth)
                sub_med_count +=1
                
        lat_count.append(sub_lat_count)
        med_count.append(sub_med_count)
    return lat_depth, med_depth, med_count, lat_count

conv_lat_depth, conv_med_depth, conv_med_count, conv_lat_count = lat_med_depth(cntl_lat_list,cntl_depth_list)
colon_lat_depth, colon_med_depth ,  colon_med_count, colon_lat_count= lat_med_depth(cntl_lat_list_colon,cntl_depth_list_colon)
skin_lat_depth, skin_med_depth , skin_med_count, skin_lat_count= lat_med_depth(cntl_lat_list_skin,cntl_depth_list_skin)
conv_lat_depth_i, conv_med_depth_i , conv_med_count_i, conv_lat_count_i= lat_med_depth(cntl_lat_list_i, cntl_depth_list_i)

# %% plot depths and do permutation KS 2 sample test of spike density

# Figure 2 b,e
import seaborn as sns
from scipy.stats import permutation_test, ks_2samp


def plot_depth(depths, spikes, total_spikes=None, color_list=["green", "gray", "blue"], bin_size_um=25, stats=False):
    plt.rc('axes', titlesize=20)     # fontsize of the axes title
    plt.rc('axes', labelsize=20)
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    fig = plt.figure(layout="constrained", figsize=(25, 20))
    ax = fig.add_subplot()
    # x.set_aspect('equal')
    ax_histy = ax.inset_axes(
        [1.2, 0, 0.4, 1],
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
        data, y="spikes", hue="names", palette=color_list, weights="weights", fill=True, ax=ax_histy, alpha=0.50
    )
    ax_histy.xaxis.label.set_fontsize(20)
    ax_histy.yaxis.label.set_fontsize(20)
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
    ax.xaxis.label.set_fontsize(20)
    ax.yaxis.label.set_fontsize(20)
    ax.spines["right"].set_visible(False)
    ax_histy.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_histy.spines["top"].set_visible(False)
    # plt.tight_layout()

    plt.figure(dpi=300)
    plt.show()


# %% plot depths

plot_depth(
    depth_dict,
    spike_dict,
    weight_dict,
    bin_size_um=25,
    color_list=["black", "gray", "silver"],
)

plot_depth(
    depth_dict,
    spike_dict,
    weight_dict,
    bin_size_um=25,
    color_list=["black", "silver"],
)
#%% plot spike density

# Figure 2c
def plot_depth_kdeonly(depths, spikes, total_spikes=None, color_list=["green", "gray", "blue"], bin_size_um=25, stats=False):
    #plt.rc('axes', titlesize=20)     # fontsize of the axes title
    #plt.rc('axes', labelsize=20)
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    fig, ax = plt.subplots( figsize=(8,8))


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

    a =sns.kdeplot(
        data, y="spikes", hue="names", palette=['black', 'black'], weights="weights", fill=False, ax=ax, alpha=1
    )
    a = sns.kdeplot(
        data, y="spikes", hue="names", palette=['black', 'white'], weights="weights", fill=True, ax=ax, alpha=0.7
    )
    a.tick_params(labelsize=8)
    ax.legend_.remove()
    ax.xaxis.label.set_visible(False)
    ax.yaxis.label.set_visible(False)
    #plt.ylim(-1500,0)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    # plt.tight_layout()
    ax.spines['left'].set_linewidth(1)
    ax.spines['bottom'].set_linewidth(1)
    plt.figure(dpi=300)
    fig.savefig("cntl_spikes5.eps", format='eps', dpi=300)
    plt.show()
    
plot_depth_kdeonly(
    depth_dict,
    spike_dict,
    weight_dict,
    bin_size_um=25,
    color_list=["black", "silver"],
    stats=False,
)


# %% get correlations

# Figure 2k, q, w Extended Data Figure 7k
def get_corrs(st_list, animal=False, recompute=False):
    colon_list = []
    skin_list = []
    for st in st_list:
        if recompute or not hasattr(st, "correlations"):
            st.get_raw_psth([[-5, 5], [-30, 30]])
            st.get_raw_firing_rate([20, 100], [[-1, 2], [-1, 25]], "bsl-subtracted", [[-1, -0.1], [-30, -1]])
            st.trial_correlation(
                window=[[-0.1, 1.1], [0, 20]], time_bin_ms=[100, 1000], dataset="raw", method="pearson"
            )
        if animal:
            colon_list.append(np.squeeze(np.nanmean(st.correlations["Barostat"][:, 3])))
            skin_list.append(np.squeeze(np.nanmean(st.correlations["Stroke"])))
        else:
            colon_list.append(np.squeeze(st.correlations["Barostat"][:,3]))
            skin_list.append(np.squeeze(st.correlations["Stroke"]))
    return colon_list, skin_list


# Figure 2k
colon_cntl_colon_list, _ = get_corrs(cntl_colon_only, False, True)

# Figure 2q
skin_cntl_colon_list, _ = get_corrs(cntl_skin_only, False, True)

# Figure 2w
conv_cntl_colon_list, conv_cntl_skin_list = get_corrs(cntl_st_list, False, True)


# Extended Figure 7k
conv_cntl_colon_list_i, conv_cntl_skin_list_i = get_corrs(cntl_st_list_i, False, True)


conv_cntl_corr_dict = {"Colon": conv_cntl_colon_list, "Skin": conv_cntl_skin_list}
conv_corr_df = pd.DataFrame(
    {
        "condition": ["colon"] * len(conv_cntl_colon_list) + ["skin"] * len(conv_cntl_skin_list),
        "corr": conv_cntl_colon_list + conv_cntl_skin_list,
    }
)

fig, ax = plt.subplots(figsize=(20, 20))
sns.violinplot(
    conv_corr_df,
    x="condition",
    y="corr",
    palette=["darkgray", "silver"],
    alpha=0.7,
    inner_kws=dict(box_width=40, whis_width=10, color=".8"),
    ax=ax,
)
sns.despine()
plt.figure(dpi=300)
plt.show()



# %% Template metrics

# Extended Data Figure 7n
def get_template_metrics(dss_name_list, dss_st_list, dss_data):
    template_list = []
    for name, st in zip(dss_name_list, dss_st_list):
        analyzer = dss_data[name]["analyzer"]
        sub_analyzer = analyzer.select_units(st.si_units[st.cluster_ids])
        templates = sub_analyzer.get_extension("template_metrics").get_data()

        template_list.append(templates)

        df = pd.concat(template_list)
    return df

cntl_conv_tm = get_template_metrics(cntl_name_list_conv, cntl_st_list, cntl_data)
cntl_colon_tm = get_template_metrics(cntl_name_list_colon, cntl_colon_only, cntl_data)
cntl_skin_tm = get_template_metrics(cntl_name_list_skin, cntl_skin_only, cntl_data)
cntl_conv_i_tm = get_template_metrics(cntl_name_list_conv_i, cntl_st_list_i, cntl_data)



# %% calculate recording stability with motion for
# extended figure 6 this is how we ran DREDge motion on all control recordings
# spikeinterface kwargs-> dependent on spikeinterface version-> may need to update `max_threads_per_worker` on newer versions
import probeinterface as pi
# first w
job_kwargs = dict(n_jobs=7, chunk_duration="1s", progress_bar=True, max_threads_per_worker=4)
si.set_global_job_kwargs(**job_kwargs)

# collect our probe and make it a multishank probegroup
probe = pi.get_probe("cambridgeneurotech", "ASSY-77-H7")
probe1 = probe.copy()
probe1.move([650, 0])

# fmt: off
wiring = [
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 62, 63, 60, 61, 58, 59, 56, 54, 52,
    50, 48, 57, 53, 51, 49, 55, 9, 15, 13, 11, 7, 14, 12, 10, 8, 6, 5, 4, 3, 2, 1, 0, 17, 16, 19, 18, 21,
    20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30,
]
# fmt: on

final_wiring = wiring + list(np.array(wiring) + 64)
multishank = pi.ProbeGroup()
multishank.add_probe(probe)
multishank.add_probe(probe1)
multishank.set_global_device_channel_indices(final_wiring)



# %% Compute motion with DREDge on all datasets in a folder path
# I like to run garbage collection for each dataset to reduce overwhelming my local computer
import gc

folder_root = Path(r"file path here")
folder_list = [folder for folder in folder_root.glob("*") if folder.is_dir()]

motions = []
infos = []
# iterate through each dataset individually
for folder in folder_list:
    gc.collect()

    if folder.stem[0] == "_":
        file_name = folder / (folder.stem[1:] + ".rhd")
    else:

        file_name = folder / (folder.stem + ".rhd")

    folder_loc = folder / "fixed_map"
    recording_raw = si.read_intan(file_name, stream_id="0") # amplifier data in stream 0

    chan_info = recording_raw.neo_reader._ordered_channel_info
    # define bad channels as those with excessive high impedance and remove to reduce artifacts
    bad_channels = [
        chan["native_channel_name"] for chan in chan_info if chan["electrode_impedance_magnitude"] / 1000000 > 1.5
    ]
    recording = si.unsigned_to_signed(recording_raw)
    rec = recording.set_probegroup(multishank)

    rec = rec.remove_channels(bad_channels)
    # data needs to be filtered and referenced for analysis-> just using spikeinterface defaults
    rec_f = si.bandpass_filter(rec)
    rec_cmr = si.common_reference(rec_f)

    # each recording has two probes because a probe group is a stacked set of probes so run motion on each probe in the
    # the group individually
    recs_dict = rec_cmr.split_by()

    for probe, sub_rec in enumerate(recs_dict.values()):
        motion, info = si.compute_motion(sub_rec, output_motion_info=True, folder=folder_loc / rf"motion/{probe}")
        motions.append(motion)
        infos.append(info)
    gc.collect()

# %% plot the motion in recordings both as a motion vector and as a raster of spikes
# used for Extended Data Figure 6 c and d example motion trace
# once we have the motion we can just load the values. I did this for plotting.
# %% calculate the values
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors
from matplotlib.pyplot import colormaps
from mpl_toolkits.axes_grid1 import make_axes_locatable

for folder in [folder_list[2]]:
    animal = folder.stem
    motion0 = si.load_motion_info(folder / "fixed_map/motion/0")
    motion1 = si.load_motion_info(folder / "fixed_map/motion/1/")

    for i, info in enumerate([motion0, motion1]):
        fig, ax = plt.subplots(figsize=(15, 10), dpi=300)
        si.plot_drift_raster_map(
            info["peaks"],
            info["peak_locations"],
            ax=ax,
            immediate_plot=True,
            recording=None,
            sampling_frequency=30_000,
            scatter_decimate=10,
            color_amplitude=True,
            cmap="inferno",
        )
        # norm = colors.Normalize(info['peaks']['amplitude'].min(),info['peaks']['amplitude'].max())
        cmap = colormaps["inferno"]
        amps_abs = np.abs(info["peaks"]["amplitude"])
        q_95 = np.quantile(amps_abs, 0.95)

        if q_95 > 0:
            normalized_amps = amps_abs / q_95
        else:
            normalized_amps = np.zeros_like(amps_abs)

        c = cmap(normalized_amps)

        norm = colors.Normalize(
            vmin=0,
            vmax=q_95,
            clip=True,
        )

        mappable = cm.ScalarMappable(
            norm=norm,
            cmap=colormaps["inferno"],
        )

        # Some Matplotlib versions expect an associated array
        mappable.set_array(amps_abs)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        # mappable = cm.ScalarMappable(norm=norm, cmap='inferno')
        fig.colorbar(mappable, cax=cax, label="Absolute amplitude (µV)")
        fig.savefig(f"Colorbar_{i}_drift_raster_map.eps", format="eps")



# %% demonstrate filter referencing Extended Data 6e
raw = si.plot_traces(rec, order_channel_by_depth=True, time_range=(3900-3901.2), add_legend=False)
filtered = si.plot_traces(rec_f, order_channel_by_depth=True, time_range=(3900-3901.2), add_legend=False)
referenced =  si.plot_traces(rec_cmr, order_channel_by_depth=True, time_range=(3900-3901.2), add_legend=False)



# %% Figure 2 similarity scores (displayed in Extended Data Figure 6g)
from spikeinterface.postprocessing.template_similarity import compute_similarity_with_templates_array
from spikeinterface.core.template_tools import get_dense_templates_array

similarity_final = []
file_path = Path(r"file path here")


folders = [path for path in file_path.glob("*") if path.is_dir()]


stim_list = []
analyzer_list = []
for folder in folders[14:15]:
    stim_data = sa.StimulusData(folder)
    stim_data.get_all_files()
    stim_list.append(stim_data)
    analyzer = si.load_sorting_analyzer(folder=folder / "fixed_map/final_analyzer")
    analyzer_list.append(analyzer)


event_list_dig = []
event_list_ana = []
for stim in stim_list:
    event_list_dig.append(stim.digital_events)
    event_list_ana.append(stim.dig_analog_events)


for idx, analyzer in enumerate(analyzer_list):
    recording = analyzer.recording
    sorting = analyzer.sorting
    sparsity = analyzer.sparsity
    stim1_recordings = []
    stim1_sortings = []
    stim2_recordings = []
    stim2_sortings = []
    for idy, event in enumerate(event_list_dig[idx]["DIGITAL-IN-01"]["events"]):
        start = event
        end = start + event_list_dig[idx]["DIGITAL-IN-01"]["lengths"][idy]
        stim1_recordings.append(recording.frame_slice(start, end))
        stim1_sortings.append(sorting.frame_slice(start, end))
    for idz, sorting1 in enumerate(stim1_sortings):
        sorting1.register_recording(stim1_recordings[idz])
    for idy, event in enumerate(event_list_ana[idx]["0"]["events"]):
        start = event
        end = start + event_list_ana[idx]["0"]["lengths"][idy]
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
        folder=folder / "fixed_map/stroke_analyzer",
        sparsity=sparsity,
    )

    stim2_analyzer = si.create_sorting_analyzer(
        recording=stim2_recording,
        sorting=stim2_sorting,
        format="binary_folder",
        folder=folder / "fixed_map/baro_analyzer",
        sparsity=sparsity,
    )

    stim1_analyzer.compute(["random_spikes", "waveforms", "templates"])
    stim2_analyzer.compute(["random_spikes", "waveforms", "templates"])

    templates_stim1 = get_dense_templates_array(stim1_analyzer)
    templates_stim2 = get_dense_templates_array(stim2_analyzer)
    sim = compute_similarity_with_templates_array(
        templates_stim1, templates_stim2, "cosine", sparsity=sparsity, other_sparsity=sparsity
    )
    similarity = np.diagonal(sim)
    # these values go into Extended Data Figure 6g
    similarity_final.append(similarity) 

# %% qc stuff for control in vivo data
# Extended Data Figure 6h,i,j,k,l

# dictionary helper function
def _dict_helper(sub_dict, key):
    if key in sub_dict:
        return sub_dict[key].cluster_ids
    else:
        return np.array([])

# helper to convert numbers to types
def def_type(df):
    if df == 2:
        return "responsive"
    elif df == 1:
        return "good"
    else:
        return "bad"


qc_list = []
for data_set, value in cntl_data.items():
    print(data_set)
    qm = value["analyzer"].get_extension("quality_metrics").get_data()
    good_units = _dict_helper(cntl_st_conv_i, data_set)
    good_units = np.concatenate((good_units, _dict_helper(cntl_st_conv, data_set)))
    good_units = np.concatenate((good_units, _dict_helper(cntl_colon_only_st, data_set)))
    good_units = np.concatenate((good_units, _dict_helper(cntl_skin_only_st, data_set)))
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
# Extended Data Figure 6h,i,j,k,l
cntl_df.to_csv("Figure2_cntl_qcmetrics.csv")