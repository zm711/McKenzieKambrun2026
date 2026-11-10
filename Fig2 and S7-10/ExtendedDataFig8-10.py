""""

This file is for analysis of stroke pinch and dual stroke+colon distension experiments
Extended Data Figure 8 & 9 & 10. Code is very interatively since we stored all of the new 
recordings in the same folder. We just subselect from the same dataset and divide
"""

# %% prep workspace

import spikeinterface.core as si
from pathlib import Path
import numpy as np
import spikeanalysis as sa



# set multiprocessing for spikeinterface
job_kwargs = dict(n_jobs=7)
si.set_global_job_kwargs(**job_kwargs)

# util function to convert the list to a dict
# this is because some of my functions take a dict and some take a list
def isi_csa_dict(st_list, st_name):

    return {k: v for k, v in zip(st_name, st_list)}


analysis_path = Path(r"path to data S8-10")
folders = [folder for folder in analysis_path.glob("*") if folder.is_dir()]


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
                    # we want to check the units that don't pass qc so call it "bad analyzer"
                    bad_analyzer = si.load_sorting_analyzer(sub_folder)
                except:
                    bad_analyzer = None

        data_dict[data_name]["sorting"] = analyzer.sorting
        data_dict[data_name]["analyzer"] = analyzer

    return data_dict


cntl_data = get_data(folders)


# %% helper functions. 

#  We have multiple datasets run to get pre and post treatment which were used for 
# these extended figures. Rather than create reusable multiple figure versions of the
# code that subdivides datasets I just recreated the code for each supplemental figures
# then sliced the data into its appropriate subset. this is the opposite of DRY principles
# but for convenience it was done.

def _split_by_time(stim, dataset, dig=True):
    """
    stim: StimulusData object
    windows: list of the windows we want to analyze
    channels: dict of old channel and new channel
    """
    # time is in minutes of recording-> multiply by 60 to get seconds
    # will convert to samples in a later function
    if dataset == "ck60":
        window = (0, 84 * 60) 
    elif dataset == "ck80":
        window = (0, 85 * 60)
    elif dataset == "ck90":
        window = (0, 83 * 60)
    elif dataset == "ck21":
        window = (0, 84 * 60)
    elif dataset == "ck24":
        window = (0, 53 * 60)
    elif dataset == "ck23":
        window = (0, 66 * 60)
    elif dataset == "ck25":
        window = (0, 52 * 60)
    elif dataset == "ck27":
        window = (0, 38 * 60)
    elif dataset == "ck28":
        window = (0, 38 * 60)
    elif dataset == "ck29":
        window = (0, 38 * 60)
    elif dataset == "ck51":
        window = (0, 38 * 60)
    elif dataset == "ck52":
        window = (0, 38 * 60)
    elif dataset == "ck53":
        window = (0, 38 * 60)
    elif dataset == "ck54":
        window = (0, 38 * 60)
    else:
        return

    sr = stim.sample_frequency

    if dig:
        digital_events = stim.digital_events
    else:
        digital_events = stim.dig_analog_events

    window_in_samples = [int(x * sr) if x != -1 else -1 for x in window]

    for stim_name, stim_events in digital_events.items():
        events = np.array(stim_events["events"])

        mask = np.logical_and(events > window_in_samples[0], events < window_in_samples[1])

        stim_events["events"] = events[mask]
        stim_events["lengths"] = np.array(stim_events["lengths"])[mask]
        stim_events["trial_groups"] = np.array(stim_events["trial_groups"])[mask]

# only analyze 80 mmHg for supp figures
def _baro_80(stim):

    dig_analog = stim.dig_analog_events
    mask = np.array(dig_analog["0"]["trial_groups"]) == 16.0

    dig_analog["0"]["events"] = np.array(dig_analog["0"]["events"])[mask]
    dig_analog["0"]["lengths"] = np.array(dig_analog["0"]["lengths"])[mask]
    dig_analog["0"]["trial_groups"] = np.array(dig_analog["0"]["trial_groups"])[mask]


def get_stimulus(folders: list):

    stim_dict = {}

    for folder in folders:

        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]

        stim = sa.StimulusData(folder, recordingless=True)
        stim.get_all_files()
        _baro_80(stim)
        # split the digital stimuli and the analog channel stimuli (baro)
        _split_by_time(stim, data_name, dig=True)
        _split_by_time(stim, data_name, dig=False)
        stim_dict[data_name] = stim
    return stim_dict


cntl_stim = get_stimulus(folders)


# %% generate spikeanalysis data


def get_st(stim_dict: dict, data_dict: dict, z_params):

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


# %% define the isi curation + firing rate (data must handle pinch, stroke, baro)


def isi_csa(
    st_dict, curate_args=dict(any=False, stims=["Colon-Opto", "Skin-Opto"]), excited=True, target="colon", heatmap=False
):
    """
    Takes in dict of st's and curate_args kwargs (what would go into a CuratedSpikeAnalysis.curate_isi() funntion)
    """

    csa_list = []
    name_list = []
    baro = False
    stroke = False
    pinch = False
    if not curate_args["any"]:
        if "stims" not in curate_args:
            baro = True
            stroke = True
            pinch = True
        else:
            for stim in curate_args["stims"]:
                if stim == "Barostat":
                    baro = True
                elif stim == "Stroke":
                    stroke = True
                elif stim == "Pinch":
                    pinch = True
    else:
        baro = False
        stroke = False
        pinch = False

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
        print(f"{name=}\n")
        st.get_interspike_intervals()
        st.compute_isi_distribution([6, 6, 40], [1, 1, 1])
        st.compute_isi_responsivity(0.05)
        print(len(st.cluster_ids))
        csa = sa.CuratedSpikeAnalysis(st=st)
        # first we curate by isi responsivity. This filters out a lot of units which are not changing from baseline
        csa.curate_isi(**curate_args)
        # then we curate based on if we are doing baro or stroke
        if len(csa.cluster_ids) == 0:
            print("boo")
            continue
        if baro:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 500], [[0, 1], [0, 1], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-1.5, -0.1], [-30, -1]]
            )
            mean_firing_rate = csa.mean_firing_rate["Barostat"]
            # first we make sure neurons reach their peak within a reasonable time frame of balloon dilation
            # some neurons have random bursts in the middle of the stimulus which triggers isi but isn't real
            max_min_indices = np.argmax(comp * (func(mean_firing_rate[:, :, :])), axis=2)
            # eighty takes longer to blow up so we need give a little more time
            eighty_bool = max_min_indices[:, :] < (6.5 / 0.5)
            eighty_bool = np.squeeze(eighty_bool)

            eighty_bool_auc = np.nansum(comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) > 0, axis=1) >= 1
            mask = eighty_bool_auc
            if heatmap:
                neg_eighty_bool_auc = (
                    np.nansum(comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) < 0, axis=1) >= 1
                )

                mask = np.logical_or(eighty_bool_auc, neg_eighty_bool_auc)
            # mask = np.logical_and(mask, eighty_bool_auc)
            # look for naughty neurons and then flip to find good neurons
            # opposite_mask = np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) > 0, axis=1) >= 1
            # mask = np.logical_and(mask, ~opposite_mask)

            final_mask = np.logical_and(eighty_bool, mask)

            csa.cluster_ids = csa.cluster_ids[final_mask]
        # if we curate away our neurons the code will fail so do an intermediate check
        if len(csa.cluster_ids) == 0:
            continue
        if stroke:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 500], [[0, 1], [0, 1], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-1.5, -0.1], [-30, -1]]
            )
            mean_firing_rate = csa.mean_firing_rate["Stroke"]
            sub_mask = (func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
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
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        if pinch:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 500], [[0, 1], [0, 1], [0, 20]], "bsl-subtracted", [[-1.5, -0.1], [-1.5, -0.1], [-30, -1]]
            )
            mean_firing_rate = csa.mean_firing_rate["Pinch"]
            sub_mask = (func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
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
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        csa_list.append(csa)
        name_list.append(name)
    return csa_list, name_list




# %% pinch inhibited neurons for Extended Data Figure 8

cntl_pinch_only_i, cntl_name_list_pinch_i = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Pinch"]), excited=False
)

# %% Set groups for Extended Data Figure 10 as well

# we want to start by plotting all colon neurons regardless of how they respond to other stimuli for comparison in a heatmap
# Extended Figure 10a
cntl_colon, cntl_colon_name = isi_csa(cntl_st, curate_args=dict(any=False, stims=["Barostat"]), heatmap=True)

# then we want to look at colon-only excited neurons
# Extended Figure 10b
cntl_colon_only, cntl_name_list_colon = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Barostat"]), excited=True
)
# and colon only inhibited too
# Extended Figure 10c
cntl_colon_only_i, cntl_name_list_colon_i = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Barostat"]), excited=False
)
# finally we will look at convergent neurons (excited)
# Extended Figure 10d
cntl_st_list, cntl_name_list_conv = isi_csa(cntl_st, curate_args=dict(any=False), excited=True, heatmap=False)

# and convergent colon inhibited
# Extended Figure 10e
cntl_st_list_i, cntl_name_list_conv_i = isi_csa(cntl_st, curate_args=dict(any=False), excited=False, heatmap=False)


# %% define heatmap and traces function
def global_heatmap(st_list, name_list, c, trace=False, excited=True, stim="Barostat", title=''):

    # merge the data
    merged_st_t = sa.MergedSpikeAnalysis(st_list, name_list)
    merged_st_t.merge_data()
    # calculate stuff
    merged_st_t.get_raw_psth([[-1.5, 3], [-1.5, 3], [-30, 30]])
    merged_st_t.get_raw_firing_rate(
        [20, 20, 500],
        [[-0.5, 2], [-0.5, 3], [-10, 30]],
        mode="bsl-subtracted",
        bsl_window=[[-1.5, -0.1], [-1.5, -0.1], [-30, -1]],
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
        figsize2 = (80, 60)
        ylim = 10 if excited else 1
        title = title + 'BARO'
    else:
        figsize1 = (30, 60)
        figsize2 = (100, 60)
        ylim = 40 if excited else 20
        title = title + "OTHER"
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
            plot_kwargs=dict(cmap="vlag", fontname="Arial", fontsize=80, save=True, format="eps", title=title),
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
            plot_kwargs=dict(ylim=(-2, 2.5), save=True, format="eps", title=title),
            colors=c,
        )

#%% plot heatmaps and traces

# Extended Data Figure 8a
global_heatmap(cntl_pinch_only_i, cntl_name_list_pinch_i, c='black', trace=False, excited=False, stim='Pinch', title='pinch_i')
# Extended Data Figure 8b
global_heatmap(cntl_pinch_only_i, cntl_name_list_pinch_i, c='black', trace=True, excited=False, stim='Pinch', title='pinch_i')


# Extended Data Figure 10a 
global_heatmap(cntl_colon, cntl_colon_name, "black", False, True, "Barostat", 'all-colon')

# Extended Data Figure 10b
global_heatmap(cntl_colon_only, cntl_name_list_colon, "black", True, True, "Barostat", "colon-excited-colon")
# stroke will set the right y lim for stroke and pinch
global_heatmap(cntl_colon_only, cntl_name_list_colon, "black", True, True, "Stroke", "colon-excited-other")

# Extended Data Figure 10c
global_heatmap(cntl_colon_only_i, cntl_name_list_colon_i, "black", True, False, "Barostat", "colon-inhibited-colon")
# stroke will set the right y lim for stroke and pinch
global_heatmap(cntl_colon_only_i, cntl_name_list_colon_i, "black", True, False, "Stroke", "colon-inhibited-other")

# Extended Data Figure 10d
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", True, True, "Barostat", "conv-excit-colon")
# stroke will set the right y lim for stroke and pinch
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", True, True, "stroke", "conv-excit-other")

# Extended Data Figure 10e
global_heatmap(cntl_st_list_i, cntl_name_list_conv_i, "black", True, False, "Barostat", "conv-inhib-colon")
# stroke will set the right y lim for stroke and pinch
global_heatmap(cntl_st_list_i, cntl_name_list_conv_i, "black", True, False, "stroke", "conv-inhib-other")


# %% load data for simultaneous Extended Figure 9


analysis_path = Path(r"path to files")
folders = [folder for folder in analysis_path.glob("*") if folder.is_dir()]


def get_data(folders: list):
    _sim = [
        "ck23",
        "ck24",
        "ck25",
    ]
    data_dict = {}
    for folder in folders:

        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        if data_name not in _sim:
            continue
        data_dict[data_name] = {}

        for sub_folder in folder.glob("*"):
            if sub_folder.is_dir() and "no_dup" not in str(sub_folder):
                analyzer = si.load_sorting_analyzer(sub_folder)

        data_dict[data_name]["sorting"] = analyzer.sorting
        data_dict[data_name]["analyzer"] = analyzer

    return data_dict


cntl_data = get_data(folders)


# %% Helper functions
# this cells needs to deviate from Figure 2 because some animals were also exposed to 
# TTX/lidocaine. So we only take the pre treatment time to assess the 3 stimuli. 
# CK recorded these animals so each dataset has a time given for the pre-tx time

# helper function to only keep stimuli pre-tx for analysis of Extended Data Figure 10

def _split_by_time(stim, dataset, dig=True):
    """
    stim: StimulusData object
    windows: list of the windows we want to analyze
    channels: dict of old channel and new channel
    """

    if dataset == "ck60":
        window = (0, 84 * 60)
    elif dataset == "ck80":
        window = (0, 85 * 60)
    elif dataset == "ck90":
        window = (0, 83 * 60)
    elif dataset == "ck22":
        window = (0, 42.166667 * 60)
    elif dataset == "ck21":
        window = (0, 84 * 60)
    elif dataset == "ck24":
        window = (0, 53 * 60)
    elif dataset == "ck23":
        window = (0, 66 * 60)
    elif dataset == "ck25":
        window = (0, 52 * 60)
    else:
        return

    sr = stim.sample_frequency

    if dig:
        digital_events = stim.digital_events
    else:
        digital_events = stim.dig_analog_events

    window_in_samples = [int(x * sr) if x != -1 else -1 for x in window]
    new_digital_events = {}
    for stim_name, stim_events in digital_events.items():

        events = np.array(stim_events["events"])

        mask = np.logical_and(events > window_in_samples[0], events < window_in_samples[1])

        name = stim_events["stim"]

        new_digital_events[f"Pre-{name}"] = {}
        new_digital_events[f"Pre-{name}"]["events"] = events[mask]

        new_digital_events[f"Pre-{name}"]["lengths"] = np.array(stim_events["lengths"])[mask]
        new_digital_events[f"Pre-{name}"]["trial_groups"] = np.array(stim_events["trial_groups"])[mask]
        new_digital_events[f"Pre-{name}"]["stim"] = f"Pre-{name}"

        new_digital_events[f"Sim-{name}"] = {}
        new_digital_events[f"Sim-{name}"]["events"] = events[~mask]

        new_digital_events[f"Sim-{name}"]["lengths"] = np.array(stim_events["lengths"])[~mask]
        new_digital_events[f"Sim-{name}"]["trial_groups"] = np.array(stim_events["trial_groups"])[~mask]
        new_digital_events[f"Sim-{name}"]["stim"] = f"Sim-{name}"
    if dig:
        stim.digital_events = new_digital_events
    else:
        stim.dig_analog_events = new_digital_events


def _baro_80(stim):

    dig_analog = stim.dig_analog_events
    mask80 = np.array(dig_analog["0"]["trial_groups"]) == 16.0

    mask = mask80
    dig_analog["0"]["events"] = np.array(dig_analog["0"]["events"])[mask]
    dig_analog["0"]["lengths"] = np.array(dig_analog["0"]["lengths"])[mask]
    dig_analog["0"]["trial_groups"] = np.array(dig_analog["0"]["trial_groups"])[mask]

# CK dataset 22 had an intan issue. This fixes it posthoc
def _fix_22(stim):

    dig_events = stim.digital_events
    events = dig_events["Post-Stroke"]
    mask = np.array([True] * 30 + [False] * 30)
    dig_events["Post-Pinch"]["events"] = events["events"][~mask]
    dig_events["Post-Pinch"]["lengths"] = events["lengths"][~mask]
    dig_events["Post-Pinch"]["trial_groups"] = events["trial_groups"][~mask]
    dig_events["Post-Stroke"]["events"] = events["events"][mask]
    dig_events["Post-Stroke"]["lengths"] = events["lengths"][mask]
    dig_events["Post-Stroke"]["trial_groups"] = events["trial_groups"][mask]


def get_stimulus(folders: list):

    _sim = [
        "ck23",
        "ck24",
        "ck25",
    ]

    stim_dict = {}

    for folder in folders:

        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        if data_name not in _sim:
            continue
        stim = sa.StimulusData(folder, recordingless=True)
        stim.get_all_files()
        _baro_80(stim)
        _split_by_time(stim, data_name, dig=False)
        if data_name == "ck22":
            _fix_22(stim)
        stim_dict[data_name] = stim
    return stim_dict


cntl_stim = get_stimulus(folders)

# %% put spikeanalysis object together. 
# This code is the same as Figure 2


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


cntl_st = get_st(cntl_stim, cntl_data)

# %% define the isi curation + firing rate

# need to modify from figure 2 to account for the addition of pinch and the fact that we are
# only assessing at 80mmHg. Although we only analyze stroke and colon some datasets have pinch
# data as well. Additionally I have added an argument called heatmap, which just incldueds both
# the excited and inhibited neurons together for making these summary heatmaps which are distinct
# from our main figure heatmaps which divide between colon excited and inhibited
def isi_csa(
    st_dict, curate_args=dict(any=False, stims=["Colon-Opto", "Skin-Opto"]), excited=True, target="colon", heatmap=False
):
    """
    Takes in dict of st's and curate_args kwargs (what would go into a CuratedSpikeAnalysis.curate_isi() funntion)
    """

    csa_list = []
    name_list = []
    baro = False
    stroke = False
    pinch = False
    if not curate_args["any"]:
        if "stims" not in curate_args:
            baro = True
            stroke = True
            pinch = True
        else:
            for stim in curate_args["stims"]:
                if stim == "Barostat" or stim == "Pre-Barostat":
                    baro = True
                elif stim == "Stroke":
                    stroke = True
                elif stim == "Pinch":
                    pinch = True
    else:
        baro = False
        stroke = False
        pinch = False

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
        print(f"{name=}\n")
        st.get_interspike_intervals()
        st.compute_isi_distribution([6, 6, 6, 6, 40, 40], [1, 1, 1, 1, 1, 1])
        st.compute_isi_responsivity(0.05)
        print(len(st.cluster_ids))
        csa = sa.CuratedSpikeAnalysis(st=st)
        # first we curate by isi responsivity. This filters out a lot of units which are not changing from baseline
        csa.curate_isi(**curate_args)
        # then we curate based on if we are doing baro or stroke
        if len(csa.cluster_ids) == 0:
            print("boo")
            continue
        if baro:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 10, 10, 500, 500],
                [[0, 1], [0, 1], [0, 1], [0, 1], [0, 20], [0, 20]],
                "bsl-subtracted",
                [[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
            )
            mean_firing_rate = csa.mean_firing_rate["Pre-Barostat"]
            # first we make sure neurons reach their peak within a reasonable time frame of balloon dilation
            # some neurons have random bursts in the middle of the stimulus which triggers isi but isn't real
            max_min_indices = np.argmax(comp * (func(mean_firing_rate[:, :, :])), axis=2)
            # eighty takes longer to blow up so we need give a little more time
            eighty_bool = max_min_indices[:, :] < (10 / 0.5)
            eighty_bool = np.squeeze(eighty_bool)

            eighty_bool_auc = np.nansum(comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) > 0, axis=1) >= 1
            mask = eighty_bool_auc
            if heatmap:
                neg_eighty_bool_auc = (
                    np.nansum(comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) < 0, axis=1) >= 1
                )

                mask = np.logical_or(eighty_bool_auc, neg_eighty_bool_auc)
            # mask = np.logical_and(mask, eighty_bool_auc)
            # look for naughty neurons and then flip to find good neurons
            # opposite_mask = np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) > 0, axis=1) >= 1
            # mask = np.logical_and(mask, ~opposite_mask)

            final_mask = np.logical_and(eighty_bool, mask)

            csa.cluster_ids = csa.cluster_ids[final_mask]
        # if we curate away our neurons the code will fail so do an intermediate check
        if len(csa.cluster_ids) == 0:
            continue
        if stroke:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 10, 10, 500, 500],
                [[0, 1], [0, 1], [0, 1], [0, 1], [0, 20], [0, 20]],
                "bsl-subtracted",
                [[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
            )
            mean_firing_rate = csa.mean_firing_rate["Pre-Stroke"]
            sub_mask = (func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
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
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        if pinch:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 10, 10, 500, 500],
                [[0, 1], [0, 1], [0, 1], [0, 1], [0, 20], [0, 20]],
                "bsl-subtracted",
                [[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
            )
            mean_firing_rate = csa.mean_firing_rate["Pre-Pinch"]
            sub_mask = (func(np.mean(mean_firing_rate[:, :, :], axis=2))) > 0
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
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        csa_list.append(csa)
        name_list.append(name)
    return csa_list, name_list


# %% curate data as described above


# Extended Data Figure 9b
cntl_st_list, cntl_name_list_conv = isi_csa(
    cntl_st, curate_args=dict(any=False, stims=["Pre-Barostat", "Stroke"]), excited=True
)
# Extended Data Figure 9c
cntl_st_list_i, cntl_name_list_conv_i = isi_csa(
    cntl_st, curate_args=dict(any=False, stims=["Pre-Barostat", "Stroke"]), excited=False
)
# Extended Data Figure 9a
conv_heatmap, conv_heatmap_name = isi_csa(
    cntl_st, curate_args=dict(any=False, stims=["Pre-Barostat", "Stroke"]), excited=True, heatmap=True
)



# util function to convert the list to a dict
# this is because some of my functions take a dict and some take a list
def isi_csa_dict(st_list, st_name):

    return {k: v for k, v in zip(st_name, st_list)}


cntl_conv_dict = isi_csa_dict(cntl_st_list, cntl_name_list_conv)
cntl_conv_dict_i = isi_csa_dict(cntl_st_list_i, cntl_name_list_conv_i)


# %% define global heatmap function
# as described in Figure 2, but with the ability to handle the appropriate number of stimuli

def global_heatmap(st_list, name_list, c, trace=False, excited=True, stim="Barostat", title=''):

    # merge the data
    merged_st_t = sa.MergedSpikeAnalysis(st_list, name_list)
    merged_st_t.merge_data()
    # calculate stuff
    merged_st_t.get_raw_psth([[-1.5, 3], [-1.5, 3], [-30, 30], [-30, 30]])
    merged_st_t.get_raw_firing_rate(
        [20, 20, 500, 500],
        [[-0.5, 2], [-0.5, 3], [-10, 30], [-10, 30]],
        mode="bsl-subtracted",
        bsl_window=[[-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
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
        figsize2 = (80, 60)
        ylim = 10 if excited else 1
        title = title + "BARO"
    else:
        figsize1 = (30, 60)
        figsize2 = (100, 60)
        ylim = 40 if excited else 20
        title = title + "OTHER"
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
            plot_kwargs=dict(cmap="vlag", fontname="Arial", fontsize=80, save=True, format="eps", title=title + "sim"),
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
        # also different structure to help with getting the same code run to generate both colon and non colon data
        for i in range(2):
            curr_name = "Other" if i == 0 else "Baro"
            ymin = -1.5
            if excited:
                ylim = 20 if i == 0 else 15
            else:
                ymin = -4 if i == 0 else -1.5
                ylim = 1.5 if i == 0 else 12
            plotter.plot_response_trace(
                "raw",
                by_trialgroup=True,
                show_stim=False,
                sem=True,
                plot_kwargs=dict(ylim=(ymin, ylim), save=True, format="eps", title=title + f"conv_inhib_{curr_name}"),
                colors=c,
            )


# %%
# Extended Data Figure 9a
global_heatmap(conv_heatmap, conv_heatmap_name, "black", False, True, "Pre-Barostat")

# Extended Data Figure 9b
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", True, True, "Pre-Barostat")
# Extended Data Figure 9c
global_heatmap(cntl_st_list_i, cntl_name_list_conv_i, "black", True, False, "Pre-Barostat")


# %% average firing with options for auc/mean/max/min 
# see main figure for explanation. This is adapted for additional stimuli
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

    for key, value in st_dict.items():

        value.get_raw_psth([-30, 30])

        value.get_raw_firing_rate(
            [10, 10, 500, 500],
            [[0, 1], [0, 1], [2, 20], [2, 20]],
            "bsl-subtracted",
            [[-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
        )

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
            mean_max_mean_firing_rate = max_mean_firing_rate[0]
            final_max_firing.append(mean_max_mean_firing_rate)
            data_pts.append(1)
            data.append(max_mean_firing_rate)

        # if we don't have 2 or more neurons (one in the case of the elif) then we need to skip this animal
        else:
            continue

    final_data = np.vstack(data)
    return final_max_firing, final_data, data_pts, animal_code


# %% AUC for sim data

# Extended Data Figure 9d
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_conv_dict,
    mode="auc",
    stim="Pre-Barostat",
    latency_s=4,
)
# Extended Data Figure 9d
cntl_firing_sim, cntl_neurons_pts_sim, cntl_neuron_n_sim, cntl_code_sim = average_firing(
    cntl_conv_dict,
    mode="auc",
    stim="Sim-Barostat",
    latency_s=4,
)


# %% load analysis for lidocaine experiments
# most of the structure for this is similar to Figure 2

analysis_path = Path(r"path to files")
folders = [folder for folder in analysis_path.glob("*") if folder.is_dir()]

def get_data(folders: list):
    # these are the lidocaine datasets CK did within the mixed lidocaine non-lidocaine folder
    _lido = ["ck27", "ck28", "ck29", "ck51", "ck52" , "ck53", "ck54"]
    data_dict = {}
    for folder in folders:

        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        if data_name not in _lido:
            continue
        data_dict[data_name] = {}

        for sub_folder in folder.glob("*"):
            # no_dup was for an old dataset. Still here for historical reasons.
            if sub_folder.is_dir() and "no_dup" not in str(sub_folder):
                analyzer = si.load_sorting_analyzer(sub_folder)


        data_dict[data_name]["sorting"] = analyzer.sorting
        data_dict[data_name]["analyzer"] = analyzer

    return data_dict


cntl_data = get_data(folders)


# %% get stimulus data and load into a StimulusData object
# this cells needs to deviate from Figure 2 because some animals were also exposed to 
# TTX/lidocaine. So we only take the pre treatment time to assess the 3 stimuli. 
# CK recorded these animals so each dataset has a time given for the pre-tx time

# helper function to set up the pre and post lidocaine based on the tx time recorded
# by CK
def _split_by_time(stim, dataset, dig=True):
    """
    stim: StimulusData object
    windows: list of the windows we want to analyze
    channels: dict of old channel and new channel
    """

    if dataset == "ck27":
        window = (0, 38 * 60)
    elif dataset == "ck28":
        window = (0, 38 * 60)
    elif dataset == "ck29":
        window = (0, 38 * 60)
    elif dataset == "ck51":
        window = (0, 38 * 60)
    elif dataset == "ck52":
        window = (0, 38 * 60)
    elif dataset == "ck53":
        window = (0, 38 * 60)
    elif dataset == "ck54":
        window = (0, 38 * 60)
    else:
        return

    sr = stim.sample_frequency

    if dig:
        digital_events = stim.digital_events
    else:
        digital_events = stim.dig_analog_events

    window_in_samples = [int(x * sr) if x != -1 else -1 for x in window]
    new_digital_events = {}
    for stim_name, stim_events in digital_events.items():

        events = np.array(stim_events["events"])

        mask = np.logical_and(events > window_in_samples[0], events < window_in_samples[1])

        name = stim_events["stim"]

        new_digital_events[f"Pre-{name}"] = {}
        new_digital_events[f"Pre-{name}"]["events"] = events[mask]

        new_digital_events[f"Pre-{name}"]["lengths"] = np.array(stim_events["lengths"])[mask]
        new_digital_events[f"Pre-{name}"]["trial_groups"] = np.array(stim_events["trial_groups"])[mask]
        new_digital_events[f"Pre-{name}"]["stim"] = f"Pre-{name}"

        new_digital_events[f"Post-{name}"] = {}
        new_digital_events[f"Post-{name}"]["events"] = events[~mask]

        new_digital_events[f"Post-{name}"]["lengths"] = np.array(stim_events["lengths"])[~mask]
        new_digital_events[f"Post-{name}"]["trial_groups"] = np.array(stim_events["trial_groups"])[~mask]
        new_digital_events[f"Post-{name}"]["stim"] = f"Post-{name}"
    if dig:
        stim.digital_events = new_digital_events
    else:
        if dataset == "ck28":
            # this dataset has one messed up trial group in the middle
            new_digital_events["Post-Barostat"]["events"] = new_digital_events["Post-Barostat"]["events"][1:]
            new_digital_events["Post-Barostat"]["lengths"] = new_digital_events["Post-Barostat"]["lengths"][1:]
            new_digital_events["Post-Barostat"]["trial_groups"] = new_digital_events["Post-Barostat"]["trial_groups"][
                1:
            ]
        stim.dig_analog_events = new_digital_events

# only look at baro 80 for supp figure
def _baro_80(stim):

    dig_analog = stim.dig_analog_events
    mask = np.array(dig_analog["0"]["trial_groups"]) == 16.0

    dig_analog["0"]["events"] = np.array(dig_analog["0"]["events"])[mask]
    dig_analog["0"]["lengths"] = np.array(dig_analog["0"]["lengths"])[mask]
    dig_analog["0"]["trial_groups"] = np.array(dig_analog["0"]["trial_groups"])[mask]

# 22 had a mistake in the Intan file that was fixed in the notebook this didn't effect
# the lidocaine data but is here for historical reasons
def _fix_22(stim):

    dig_events = stim.digital_events
    events = dig_events["Post-Stroke"]
    mask = np.array([True] * 30 + [False] * 30)
    dig_events["Post-Pinch"]["events"] = events["events"][~mask]
    dig_events["Post-Pinch"]["lengths"] = events["lengths"][~mask]
    dig_events["Post-Pinch"]["trial_groups"] = events["trial_groups"][~mask]
    dig_events["Post-Stroke"]["events"] = events["events"][mask]
    dig_events["Post-Stroke"]["lengths"] = events["lengths"][mask]
    dig_events["Post-Stroke"]["trial_groups"] = events["trial_groups"][mask]


def get_stimulus(folders: list):

    _lido = ["ck27", "ck28", "ck29", "ck51", "ck52", "ck53", "ck54"]

    stim_dict = {}

    for folder in folders:

        data_name = folder.stem.split("_")[0].lower()
        if len(folder.stem.split("_")) == 3:
            data_name = data_name + folder.stem.split("_")[1]
        if data_name not in _lido:
            continue
        stim = sa.StimulusData(folder, recordingless=True)
        stim.get_all_files()
        _baro_80(stim)
        _split_by_time(stim, data_name, dig=True)
        _split_by_time(stim, data_name, dig=False)
        if data_name == "ck22":
            _fix_22(stim)
        stim_dict[data_name] = stim
    return stim_dict


cntl_stim = get_stimulus(folders)


# %% create spikeanalysis object (st) like always and load into dictionary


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


cntl_st = get_st(cntl_stim, cntl_data)


# %% define the isi curation + firing rate
# need to modify from figure 2 to account for the addition of pinch and the fact that we are
# only assessing at 80mmHg

def isi_csa(st_dict, curate_args=dict(any=False, stims=["Colon-Opto", "Skin-Opto"]), excited=True, target="colon"):
    """
    Takes in dict of st's and curate_args kwargs (what would go into a CuratedSpikeAnalysis.curate_isi() funntion)
    """

    csa_list = []
    name_list = []
    baro = False
    stroke = False
    pinch = False
    if not curate_args["any"]:
        if "stims" not in curate_args:
            baro = True
            stroke = True
            pinch = True
        else:
            for stim in curate_args["stims"]:
                if stim == "Barostat" or stim == "Pre-Barostat" or stim == "Post-Barostat":
                    baro = True
                    print("yes")
                elif stim == "Stroke":
                    stroke = True
                elif stim == "Pinch":
                    pinch = True
    else:
        baro = False
        stroke = False
        pinch = False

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
        print(f"{name=}\n")
        st.get_interspike_intervals()
        st.compute_isi_distribution([6, 6, 6, 6, 40, 40], [1, 1, 1, 1, 1, 1])
        st.compute_isi_responsivity(0.05)
        print(len(st.cluster_ids))
        csa = sa.CuratedSpikeAnalysis(st=st)
        # first we curate by isi responsivity. This filters out a lot of units which are not changing from baseline
        csa.curate_isi(**curate_args)
        # then we curate based on if we are doing baro or stroke
        if len(csa.cluster_ids) == 0:
            print("boo")
            continue
        if baro:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 10, 10, 500, 500],
                [[0, 1], [0, 1], [0, 1], [0, 1], [0, 20], [0, 20]],
                "bsl-subtracted",
                [[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
            )
            mean_firing_rate = csa.mean_firing_rate["Pre-Barostat"]
            # first we make sure neurons reach their peak within a reasonable time frame of balloon dilation
            # some neurons have random bursts in the middle of the stimulus which triggers isi but isn't real
            max_min_indices = np.argmax(comp * (func(mean_firing_rate[:, :, :])), axis=2)
            # eighty takes longer to blow up so we need give a little more time
            eighty_bool = max_min_indices[:, :] < (6.5 / 0.5)
            eighty_bool = np.squeeze(eighty_bool)

            eighty_bool_auc = np.nansum(comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) > 0, axis=1) >= 1
            neg_eighty_bool_auc = np.nansum(comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) < 0, axis=1) >= 1

            mask = np.logical_or(eighty_bool_auc, neg_eighty_bool_auc)
            # mask = np.logical_and(mask, eighty_bool_auc)
            # look for naughty neurons and then flip to find good neurons
            # opposite_mask = np.nansum(-1 * comp * np.nansum(func(mean_firing_rate[:, :, :]), axis=2) > 0, axis=1) >= 1
            # mask = np.logical_and(mask, ~opposite_mask)

            final_mask = np.logical_and(eighty_bool, mask)

            csa.cluster_ids = csa.cluster_ids[final_mask]
        # if we curate away our neurons the code will fail so do an intermediate check
        if len(csa.cluster_ids) == 0:
            continue
        if stroke:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 10, 10, 500, 500],
                [[0, 1], [0, 1], [0, 1], [0, 1], [0, 20], [0, 20]],
                "bsl-subtracted",
                [[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
            )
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
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        if pinch:
            csa.get_raw_psth([-30, 30])
            csa.get_raw_firing_rate(
                [10, 10, 10, 10, 500, 500],
                [[0, 1], [0, 1], [0, 1], [0, 1], [0, 20], [0, 20]],
                "bsl-subtracted",
                [[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
            )
            mean_firing_rate = csa.mean_firing_rate["Pinch"]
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
        # if we curate away our neurons we now need to skip the animal from eing appended to data
        if len(csa.cluster_ids) == 0:
            continue
        csa_list.append(csa)
        name_list.append(name)
    return csa_list, name_list

# assess that lidocaine is numbing the skin
cntl_stroke_only, cntl_name_list_stroke = isi_csa(
    cntl_st, curate_args=dict(any=False, exclusive=True, stims=["Pre-Stroke"]), excited=True
)
# make dict version
cntl_skin_only_st = isi_csa_dict(cntl_stroke_only, cntl_name_list_stroke)
# see what lidocaine does to convergent neurons
cntl_st_list, cntl_name_list_conv = isi_csa(cntl_st, curate_args=dict(any=False), excited=True)
# make dict version
cntl_conv_dict = isi_csa_dict(cntl_st_list, cntl_name_list_conv)


# %% define global heatmap function
# this is a modified version from Figure 2 code due to the fact I need to account for 3 stimuli rather than 2
# otherwise it follows the same structure


def global_heatmap(st_list, name_list, c, trace=False, excited=True, stim="Barostat"):

    # merge the data
    merged_st_t = sa.MergedSpikeAnalysis(st_list, name_list)
    merged_st_t.merge_data()
    # calculate stuff
    merged_st_t.get_raw_psth([[-1.5, 3], [-1.5, 3], [-1.5, 3], [-1.5, 3], [-30, 30], [-30, 30]])
    merged_st_t.get_raw_firing_rate(
        [20, 20, 20, 20, 500, 500],
        [[-0.5, 3], [-0.5, 3], [-0.5, 3], [-0.5, 3], [-10, 30], [-10, 30]],
        mode="bsl-subtracted",
        bsl_window=[[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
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
        ymin = -5

    if stim == "Barostat":
        figsize1 = (100, 60)
        figsize2 = (80, 60)
        ylim = 10 if excited else 1
    else:
        figsize1 = (30, 60)
        figsize2 = (100, 60)
        ylim = 40 if excited else 5
    if not trace:
        indices = plotter.plot_raw_firing(
            figsize=figsize1,
            plot_kwargs=dict(
                cmap="vlag", fontname="Arial", fontsize=40, save=True, format="eps", title="colon-only-colon"
            ),
            bar=bar,
            show_stim=False,
            indices=True,
        )
        plotter.plot_raw_firing(
            figsize=figsize2,
            sorting_index=list(func(list(indices[stim]))),
            plot_kwargs=dict(
                cmap="vlag", fontname="Arial", fontsize=80, save=True, format="eps", title="colon-only-skin"
            ),
            bar=bar,
            show_stim=False,
        )
        if not excited and stim == "Barostat":
            plotter.plot_raw_firing(
                figsize=figsize1,
                sorting_index=list(func(list(indices[stim]))),
                plot_kwargs=dict(
                    cmap="vlag", fontname="Arial", fontsize=20, save=True, format="eps", title="conv_inh_colo"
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
            plot_kwargs=dict(ylim=(ymin, ylim), save=True, format="eps", title="conv-inhib-b"),
            colors=c,
        )


# %% plot the heat maps

# Extended Data Figure 8c
global_heatmap(cntl_stroke_only, cntl_name_list_stroke, "black", False, True, "Pre-Skin")
global_heatmap(cntl_stroke_only, cntl_name_list_stroke, "black", False, True, "Post-Skin")

# Extended Data Figure 8e
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", False, True, "Pre-Barostat")
global_heatmap(cntl_st_list, cntl_name_list_conv, "black", False, True, "Post-Barostat")



# Firing rates lido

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

    for key, value in st_dict.items():

        value.get_raw_psth([[-1.5, 3], [-1.5, 3], [-1.5, 3], [-1.5, 3], [-30, 30], [-30, 30]])

        value.get_raw_firing_rate(
            [20, 20, 20, 20, 500, 500],
            [[-0.5, 3], [-0.5, 3], [-0.5, 3], [-0.5, 3], [-10, 30], [-10, 30]],
            mode="bsl-subtracted",
            bsl_window=[[-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-1.5, -0.1], [-30, -1], [-30, -1]],
        )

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
            mean_max_mean_firing_rate = max_mean_firing_rate[0]
            final_max_firing.append(mean_max_mean_firing_rate)
            data_pts.append(1)
            data.append(max_mean_firing_rate)

        # if we don't have 2 or more neurons (one in the case of the elif) then we need to skip this animal
        else:
            continue

    final_data = np.vstack(data)
    return final_max_firing, final_data, data_pts, animal_code



# %% for skin for pre-post lido
# Extended Data Figure 8d
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_skin_only_st,
    mode="auc",
    stim="Pre-Stroke",
    # latency_s=.5,
)
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_skin_only_st,
    mode="auc",
    stim="Pre-Stroke",
    # latency_s=.5,
)

# %% colon data for pre-post lido
# Extended Data Figure 8f
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_conv_dict,
    mode="auc",
    stim="Pre-Barostat",
    latency_s=4,
)
cntl_firing, cntl_neurons_pts, cntl_neuron_n, cntl_code = average_firing(
    cntl_conv_dict,
    mode="auc",
    stim="Post-Barostat",
    latency_s=4,
)