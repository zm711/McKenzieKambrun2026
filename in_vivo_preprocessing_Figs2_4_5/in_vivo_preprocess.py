"""

This file is our pipeline for converting raw Intan files into spikeinterface objects
for further analysis. All in vivo datasets went through this exact pipeline. There is one 
manual confirmation step where units are plotted with spikeinterface widgets to ensure
that QC steps did not miss any noise artifacts/MUA.
"""


import spikeinterface.full as si
import probeinterface as pi
from pathlib import Path
import numpy as np
import spikeanalysis as sa


# spikeinterface kwargs. These have changed between versions so it is possible
# max_threads_per_worker will need to be changed to its new argument
# this was run on python 3.11 with spikeinterface 0.101 development code
job_kwargs = dict(n_jobs=7, chunk_duration="1s", progress_bar=True, max_threads_per_worker=4)

si.set_global_job_kwargs(**job_kwargs)

# set up our probe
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

# wire the probe
final_wiring = wiring + list(np.array(wiring) + 64)

# this code will likely be updated in future versions of spikeinterface/probeinterface so may need
# to be updated 
multishank = pi.ProbeGroup()
multishank.add_probe(probe)
multishank.add_probe(probe1)
multishank.set_global_device_channel_indices(final_wiring)

# %% Run the full pipeline
import gc

folder_list = [" list of raw intan files here"]

for folder in folder_list:
    gc.collect()

    # based on my intan file naming conventions I get my file_name
    if folder.stem[0] == "_":
        file_name = folder / (folder.stem[1:] + ".rhd")
    else:

        file_name = folder / (folder.stem + ".rhd")

    folder_loc = folder / "fixed_map" # had analyzed some data with a different map. So to ensure only correct mappings are used for
    # analysis we have added a "fixed_map" to all files
    recording_raw = si.read_intan(file_name, stream_id="0") # stream_id 0 is the amplifier data

    # we remove channels with extremely high impedance which are typically channels that are not clean or are damaged
    chan_info = recording_raw.neo_reader._ordered_channel_info
    bad_channels = [
        chan["native_channel_name"] for chan in chan_info if chan["electrode_impedance_magnitude"] / 1000000 > 1.5
    ]
    recording = si.unsigned_to_signed(recording_raw)
    rec = recording.set_probegroup(multishank)
    rec = rec.remove_channels(bad_channels)

    # sort all data with mountainsort5
    ms_sorting = si.run_sorter_by_property(
        sorter_name="mountainsort5", recording=rec, grouping_property="group", folder=folder_loc / "ms5"
    )

    # spikeinterface clean up to remove any duplicated spikes that some sorters create
    # all remove excess spikes which happen when some spike sorters pad a recording (KS did this for a while)
    no_duplicated_spikes = si.remove_duplicated_spikes(ms_sorting, censored_period_ms=0.2)
    no_excess_spikes = si.remove_excess_spikes(no_duplicated_spikes, recording=rec)
    # filter and reference our recording-sorters do this internally, but we want to do this while making our 
    # analyzer
    rec_f = si.bandpass_filter(rec)
    rec_cmr = si.common_reference(rec_f)

    analyzer = si.create_sorting_analyzer(
        sorting=no_excess_spikes, recording=rec_cmr, format="binary_folder", folder=folder_loc / "analyzer"
    )
    # compute various information about our data
    # random_spikes are a random sampling of our data, waveforms and templates get our waveforms and their averages
    # other data is pretty self-explanatory
    analyzer.compute(
        [
            "random_spikes",
            "waveforms",
            "templates",
            "noise_levels",
            "spike_locations",
            "spike_amplitudes",
            "unit_locations",
            "correlograms",
            "template_similarity",
        ]
    )
    # we remove possible redundant units (see spikeinterface code)
    cleaned_sorting = si.remove_redundant_units(
        analyzer,
    )

    clean_analyzer = analyzer.select_units(
        cleaned_sorting.unit_ids, format="binary_folder", folder=folder_loc / "analyzer_no_dup"
    )

    clean_analyzer.compute(["principal_components"])

    clean_analyzer.compute(["quality_metrics"])
    # potential merges based on Lussac method. This code has changed in recent versions of 
    # spikeinterface so will need to be adjusted to run this concept in future versions.
    pot_merges = si.get_potential_auto_merge(
        sorting_analyzer=clean_analyzer,
        min_spikes=100,
        min_snr=4,
        max_distance_um=112.5,
        corr_diff_thresh=0.1,
        template_diff_thresh=0.10,
        contamination_thresh=0.3,
        censored_period_ms=0.3,
        refractory_period_ms=1.5,
        firing_contamination_balance=2.5,
    )
    if len(pot_merges) > 0:
        final_list = []
        for idx in range(len(pot_merges)):
            pair = pot_merges[idx]
            skip = False
            for data in final_list:
                if pair[0] in data or pair[1] in data:
                    skip = True
            if skip:
                continue

            new_pair = [i for i in pair]
            for idy in range(idx + 1, len(pot_merges)):
                other_pair = pot_merges[idy]
                if (pair[0] in other_pair) or (pair[1] in other_pair):
                    new_pair += [i for i in other_pair]
                elif other_pair[0] in new_pair or other_pair[1] in new_pair:
                    new_pair += [i for i in other_pair]
            new_pair = set(new_pair)
            final_list.append(new_pair)
        final_units = [list(units) for units in final_list]
        try:
            merged_analyzer = clean_analyzer.merge_units(final_units)
            fix_pd = False
        except AssertionError:
            merged_analyzer = clean_analyzer
    else:
        fix_pd = True
        merged_analyzer = clean_analyzer

    qc = merged_analyzer.get_extension("quality_metrics").get_data()
    locs = merged_analyzer.get_extension("unit_locations").get_data()

    fix_pd = True
    if fix_pd:
        import pandas as pd

        for column in qc.columns:
            qc[column] = pd.to_numeric(qc[column], errors="coerce")
            qc[column] = qc[column].astype(np.float64)

    # we created our qc mask based on isolation distance, silhouette, refractory period violations, and signal to noise
    qc_mask = (qc["isolation_distance"] > 30) | (np.isnan(qc["isolation_distance"]))
    qc_mask = np.logical_and(qc_mask, (qc["silhouette"] > 0.15) | (np.isnan(qc["silhouette"])))
    qc_mask = np.logical_and(qc_mask, (qc["rp_contamination"] < 0.15) | (qc["rp_violations"] / qc["num_spikes"] < 0.02))
    qc_mask = np.logical_and(qc_mask, qc["snr"] > 5)

    # need to do location--> things too far from the probe are often crazy noise.
    x_locs = locs[:, 0]
    y_locs = locs[:, 1]
    loc_mask = ~((x_locs > 342) & (x_locs < 535)) | (x_locs < -113) | (x_locs > 980)
    loc_mask = np.logical_and(loc_mask, (y_locs > -100) & (y_locs < 900))

    final_qc_mask = np.logical_and(loc_mask, qc_mask)
    final_analyzer = merged_analyzer.select_units(merged_analyzer.unit_ids[final_qc_mask])


    final_analyzer.save_as(format="binary_folder", folder=folder_loc / "final_analyzer")

    gc.collect() # garbage collection prevents ram exhaustion between files. Python is usually pretty good, but not always
    # then we delete current versions of the variables then collect again. This is just from my experience of how to process
    # multiple files locally without exhausting memory
    del (
        rec,
        recording,
        merged_analyzer,
        clean_analyzer,
        analyzer,
        rec_f,
        rec_cmr,
        qc,
        locs,
        x_locs,
        y_locs,
        qc_mask,
        no_duplicated_spikes,
    )
    gc.collect()

    stim = sa.StimulusData(folder)
    
    opto = False # set this depending on if doing opto or naturalistic stimuli
    # for opto run this
    if opto:
        stim.run_all()
        stim.set_stimulus_name({"DIGITAL-IN-01": "Colon-Opto", "DIGITAL-IN-02": "Skin-Opto"})
        stim.generate_stimulus_trains(["DIGITAL-IN-01", "DIGITAL-IN-02"], 20, 10)
    else:
        stim.run_all(stim_length_seconds=10, stim_name=["Barostat"])
        stim.set_stimulus_name({"DIGITAL-IN-01": "Stroke"})
        stim.save_events()

