from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from numba import jit
from numba.typed import List


def all_fibers_analysis(
    bin_size_3d: float = 10,
    bin_size_2d: float = 10,
    bin_size_rel: float = 10,
    max_depth: float = 1000,
    max_lateral: float = 1000,
    max_rostral: float = 1000,
    root_path: Path | str | bool = True,
    save: bool = True,
    output: bool = False,
    verbose: bool | int = False,
):
    """Analyzes a series of fiber datasets from Imaris. Files must have a rigid structure in that
    they must have VOL in the name of the volume vile, REF for the lateral and depth reference frames
    from the Position Z Reference Frame and REFROS for the rostral reference frame with the
    Position X Reference Frame.

    Parameters
    ----------
    bin_size_3d: float, default: 10
        Size of bins to use when doing 3d analysis
    bin_size_2d: float, default: 10
        Size of bins to use for doing multiple 2d analyses
    bin_size_rel: float, default: 10
        Analysis when doing dorsal horn relative analysis
    max_depth: float, default: 1000
        Maximum value to generate a range from for depth
    max_lateral: float, deafult: 1000
        Maximum value to generate a range from for laterality
    max_rostral: float default: 1000
        Maximum value to generate a range from for rostrality
    root_path Path | str | bool, default: True:
        If bool, then display a gui folder selection box to find the desired root folder
        If Path or str this should be the path to the root folder for the analysis
    save: bool, default: True
        Whether to save csv of all analyses
    output: bool, default: False
        Whether to return all dataframes
    verbose: bool | int, default: False
        Whether to display various progress bars, file information and analyses
        0 or False: Nothing displayed
        1: Display only progress bar
        2 or True: Display progress bar and time information
        3+: Display progress, time, file info, analysis info

    Returns
    -------
    data: tuple[list[df]]
        if output=True a tuple of lists of all the different dataframes is
        returned"""

    if isinstance(verbose, bool) and verbose:
        verbose = 2

    if verbose > 1:
        import time

        start = time.time()

    if isinstance(root_path, bool):
        assert root_path, "if root_path is bool it should be True..."
        from tkinter import Tk, filedialog

        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        open_file = filedialog.askdirectory()

    else:
        open_file = root_path

    dir_path = Path(open_file)
    file_list = list(dir_path.glob("./*"))
    folders = [file for file in file_list if (file.is_dir()) and ("Statistic" in file.name)]

    if output:
        depth_rostral_list = []
        depth_lateral_list = []
        lateral_rostral_list = []
        df3d_list = []
        relative_list = []

    if verbose > 0:
        from tqdm import tqdm

        folder_range = tqdm(folders, ascii=True, desc="Folders", ncols=125)
    else:
        folder_range = folders

    for folder in folder_range:
        filename_vol = list(folder.glob("./*VOL*.csv"))[0]
        vol_data = pd.read_csv(filename_vol, skiprows=3)
        filename = filename_vol.name
        if verbose > 2:
            print(filename)
        filename_rostral = list(folder.glob("./*REFROS*/*REFROS*.csv"))[0]
        rostral_data = pd.read_csv(filename_rostral, skiprows=3)
        # rostral_data = rostral_data.drop(["Position Z Reference Frame"], axis=1)

        filename_lateral = list(folder.glob("./*REF_*/*REF_DETAILED.csv"))[0]
        reference_data = pd.read_csv(filename_lateral, skiprows=3)
        # reference_data = reference_data.drop(["Position X Reference Frame"])

        # rostral_lat = _preprocess_dfs(reference_data, rostral_data)
        # all_dimension_data = _preprocess_dfs(vol_data, rostral_lat)

        ros_data = _preprocess_dfs(rostral_data, vol_data)
        ref_data = _preprocess_dfs(reference_data, vol_data)

        if verbose > 2:
            print("Analyzing depth-rostral data")
        depth_rostral = bin_dataset(
            ref_data,
            ros_data,
            bin_size_2d,
            first_dim_max=max_depth,
            second_dim="Rostral",
            second_dim_max=max_rostral,
            save=save,
            output=output,
            filename=filename,
        )
        if verbose > 2:
            print("Analyzing depth-lateral data")
        depth_lateral = bin_dataset(
            ref_data,
            ref_data,
            bin_size_2d,
            first_dim_max=max_depth,
            second_dim_max=max_lateral,
            save=save,
            output=output,
            filename=filename,
        )
        if verbose > 2:
            print("Analyzing lateral-rostral data")
        lateral_rostral = bin_dataset(
            ref_data,
            ros_data,
            bin_size_2d,
            first_dim="Lateral",
            first_dim_max=max_lateral,
            second_dim="Rostral",
            second_dim_max=max_rostral,
            save=save,
            output=output,
            filename=filename,
        )

        if verbose > 2:
            print("Analyzing 3d data")

        df3d = bin_data_3d(
            ref_data,
            ros_data,
            bin_size=bin_size_3d,
            range_depth=max_depth,
            range_lateral=max_lateral,
            range_rostral=max_rostral,
            save=save,
            output=output,
            filename=filename,
        )

        if output:
            depth_rostral_list.append(depth_rostral)
            depth_lateral_list.append(depth_lateral)
            lateral_rostral_list.append(lateral_rostral)
            df3d_list.append(df3d)

        if (max_depth == max_rostral) and (max_depth == max_lateral) and True:
            # currently there is a bug I need to track down
            try:
                relative_df = relative_bin_dat(
                    ref_data,
                    ros_data,
                    bin_size_rel,
                    max_depth,
                    max_lateral,
                    max_rostral,
                    save=save,
                    output=output,
                    filename=filename,
                )
            except Exception as err:
                relative_df = None
                if verbose > 1:
                    print(f"relative df failed with {err}")

            if output:
                relative_list.append(relative_df)

    if verbose > 1:
        print(f"\n\nTotal time = {time.time()-start} seconds")
        print(f"\nTotal time {(time.time()-start)/60} minutes")

    if output:
        return depth_rostral_list, depth_lateral_list, lateral_rostral_list, df3d_list, relative_list


_dims = ("Depth3", "Rostral", "Lateral")


def bin_dataset(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    bin_size=10,
    first_dim="Depth3",
    first_dim_max=1000,
    second_dim="Lateral",
    second_dim_max=1000,
    save: bool = True,
    output: bool = False,
    filename="",
):
    assert first_dim in _dims
    assert second_dim in _dims
    assert first_dim != second_dim
    ref_frame = "ReferenceFrame"

    if first_dim == "Rostral":
        index_first = "Position X Reference Frame"
        df = df2
    else:
        index_first = "Position Z Reference Frame"
        df = df1

    if second_dim == "Rostral":
        index_second = "Position X Reference Frame"
    else:
        index_second = "Position Z Reference Frame"

    if first_dim == "Lateral":
        midline = first_dim_max / 2
    elif second_dim == "Lateral":
        midline = second_dim_max / 2

    first_dim_data = df1[df1[ref_frame] == first_dim][index_first].to_numpy()
    second_dim_data = df2[df2[ref_frame] == second_dim][index_second].to_numpy()
    volumes = df["Volume"].to_numpy()

    bin_range_first_dim = np.arange(0, first_dim_max, bin_size)
    bin_range_second_dim = np.arange(0, second_dim_max, bin_size)

    final_volumes = List([1.0])
    first_dim_list = List([1.0])
    second_dim_list = List([1.0])

    _numba_bin_data_2d(
        first_dim_data,
        bin_range_first_dim,
        second_dim_data,
        bin_range_second_dim,
        volumes,
        final_volumes,
        first_dim_list,
        second_dim_list,
        bin_size,
    )

    first_dim_list = first_dim_list[1:]
    second_dim_list = second_dim_list[1:]
    final_volumes = final_volumes[1:]
    df2 = pd.DataFrame(
        {first_dim: list(first_dim_list), second_dim: list(second_dim_list), "Vols": list(final_volumes)}
    )
    df2["NormVols"] = df2["Vols"].div(df2["Vols"].sum(), axis=0)

    if "Lateral" in df2.columns:
        df2["Lateral"] = df2["Lateral"].apply(lambda x: x - midline)

    if save:
        df2.to_csv(filename + str(bin_size) + first_dim + second_dim + ".csv", index=False)

    if output:
        return df2


def relative_bin_dat(
    df1: pd.DataFrame, df2: pd.DataFrame, bin_size, max_depth, max_lateral, max_rostral, save, output, filename
):
    assert max_depth == max_lateral == max_rostral, "must be same for relative_bin_dat"

    assert "Rostral" in df2["ReferenceFrame"].unique(), "rostral data must be second dataframe"

    lateral_data = df1[df1["ReferenceFrame"] == "Lateral"]["Position Z Reference Frame"].to_numpy()
    volumes = df1["Volume"].to_numpy()
    lateral_range = np.arange(0, max_lateral, bin_size)
    depth_range = np.arange(0, max_depth, bin_size)

    first_half_lateral = np.arange(0, max_lateral // 2, bin_size)
    n_lateral_bins = len(first_half_lateral)
    contralateral = np.arange(max_lateral // 2, max_lateral, bin_size)

    final_lateral_volumes = List([1.0])

    _numba_bin_data_1d(volumes, bin_size, lateral_range, lateral_data, final_lateral_volumes)
    final_lateral_volumes = list(final_lateral_volumes[1:])

    rostral_data = df2[df2["ReferenceFrame"] == "Rostral"]["Position X Reference Frame"].to_numpy()
    rostral_range = np.arange(0, max_rostral, bin_size)

    final_rostral_volumes = List([1.0])
    _numba_bin_data_1d(volumes, bin_size, rostral_range, rostral_data, final_rostral_volumes)
    final_rostral_volumes = list(final_rostral_volumes[1:])

    final_depth_volumes_list = List([1.0])

    for depth_idx in range(1, 4):
        sub_lateral_min, sub_lateral_max = (
            lateral_data[(depth_idx - 1) * (n_lateral_bins // 3)],
            lateral_data[(depth_idx) * (n_lateral_bins // 3)],
        )
        depth = df1[df1["ReferenceFrame"] == f"Depth{depth_idx}"]["Position Z Reference Frame"].to_numpy()
        sub_depth = depth[(lateral_data >= sub_lateral_min) & (lateral_data < sub_lateral_max)]
        _numba_bin_data_1d(volumes, bin_size, depth_range, sub_depth, final_depth_volumes_list)

    _numba_bin_data_1d(
        volumes,
        bin_size,
        depth_range,
        df1[df1["ReferenceFrame"] == "Depth4"]["Position Z Reference Frame"].to_numpy()[
            (lateral_data >= contralateral[0]) & (lateral_data < contralateral[-1])
        ],
        final_depth_volumes_list,
    )

    final_depth_volumes_list = final_depth_volumes_list[1:]
    final_depth_volumes = np.array(final_depth_volumes_list)
    final_volumes = _sum_relative_volumes(
        final_depth_volumes,
    )

    final_df = pd.DataFrame(
        {"Bins": depth_range, "Lats": final_lateral_volumes, "Rostral": final_rostral_volumes, "Depth": final_volumes}
    )

    final_df["NormLats"] = final_df["Lats"].div(final_df["Lats"].sum(), axis=0)
    final_df["NormRostral"] = final_df["Rostral"].div(final_df["Rostral"].sum(), axis=0)
    final_df["NormDepth"] = final_df["Depth"].div(final_df["Depth"].sum(), axis=0)

    if save:
        final_df.to_csv(filename + str(bin_size) + "relative_depth" + ".csv", index=False)

    if output:
        return final_df


@jit(nopython=True, cache=True)
def _sum_relative_volumes(relative_volumes):
    n_bins = int(relative_volumes.size / 4)
    final_volumes = np.zeros((n_bins,), dtype="float64")
    for value in range(n_bins):
        final_volumes[value] = np.sum(relative_volumes[value::n_bins])

    return final_volumes


@jit(nopython=True, cache=True)
def _numba_bin_data_1d(volumes, bin_size, dim_range, dim_data, final_volumes):
    for bin_1d in dim_range:
        volume = np.sum(volumes[(dim_data >= bin_1d) & (dim_data < bin_1d + bin_size)])
        final_volumes.append(volume)


@jit(nopython=True, cache=True)
def _numba_bin_data_2d(
    first_dim_data,
    bin_range_first_dim,
    second_dim_data,
    bin_range_second_dim,
    volumes,
    final_volumes,
    first_dim_list,
    second_dim_list,
    bin_size,
):
    for bins_first in bin_range_first_dim:
        first_dim_mask = (first_dim_data >= bins_first) & (first_dim_data < bins_first + bin_size)

        for bins_second in bin_range_second_dim:
            second_dim_mask = (second_dim_data >= bins_second) & (second_dim_data < bins_second + bin_size)

            final_vol = np.sum(volumes[np.logical_and(first_dim_mask, second_dim_mask)])
            final_volumes.append(final_vol)
            first_dim_list.append(bins_first)
            second_dim_list.append(bins_second)


def bin_data_3d(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    bin_size=10,
    range_depth=1000,
    range_lateral=1000,
    range_rostral=1000,
    save=True,
    output=False,
    filename="",
):
    assert (
        "Rostral" in df2["ReferenceFrame"].unique()
    ), f"df2 must contain rostral data, {df2['ReferenceFrame'].unique()}"
    depth = df1[df1["ReferenceFrame"] == "Depth3"]["Position Z Reference Frame"].to_numpy()
    lateral = df1[df1["ReferenceFrame"] == "Lateral"]["Position Z Reference Frame"].to_numpy()
    rostral = df2[df2["ReferenceFrame"] == "Rostral"]["Position X Reference Frame"].to_numpy()

    volumes = df1["Volume"].to_numpy()

    bin_range_depth = np.arange(0, range_depth, bin_size)
    bin_range_lateral = np.arange(0, range_lateral, bin_size)
    bin_range_rostral = np.arange(0, range_rostral, bin_size)

    depth_list = List([1.0])
    rostral_list = List([1.0])
    lateral_list = List([1.0])
    volumes_list = List([1.0])

    _numba_bin_data_3d(
        depth,
        lateral,
        rostral,
        volumes,
        bin_range_depth,
        bin_range_lateral,
        bin_range_rostral,
        depth_list,
        rostral_list,
        lateral_list,
        volumes_list,
        bin_size,
    )

    depth_list = depth_list[1:]
    rostral_list = rostral_list[1:]
    lateral_list = lateral_list[1:]
    volumes_list = volumes_list[1:]

    df3d = pd.DataFrame(
        {
            "Lats": list(lateral_list),
            "Rostral": list(rostral_list),
            "Depth": list(depth_list),
            "Vols": list(volumes_list),
        }
    )
    df3d["Lats"] = df3d["Lats"].apply(lambda x: x - range_lateral / 2)
    df3d["NormVols"] = df3d["Vols"].div(df3d["Vols"].sum(), axis=0)

    if save:
        df3d.to_csv(filename + str(bin_size) + "3d_heatmap.csv", index=False)
    if output:
        return df3d


@jit(nopython=True, cache=True)
def _numba_bin_data_3d(
    depth,
    lateral,
    rostral,
    volumes,
    bin_range_depth,
    bin_range_lateral,
    bin_range_rostral,
    depth_list,
    rostral_list,
    lateral_list,
    volumes_list,
    bin_size,
):
    for bins_depth in bin_range_depth:
        depth_mask = (depth >= bins_depth) & (depth < bins_depth + bin_size)
        for bins_lateral in bin_range_lateral:
            lateral_mask = (lateral >= bins_lateral) & (lateral < bins_lateral + bin_size)
            depth_lateral_mask = np.logical_and(depth_mask, lateral_mask)
            for bins_rostral in bin_range_rostral:
                rostral_mask = (rostral >= bins_rostral) & (rostral < bins_rostral + bin_size)
                all_mask = np.logical_and(rostral_mask, depth_lateral_mask)
                final_vol = np.sum(volumes[all_mask])
                depth_list.append(bins_depth)
                lateral_list.append(bins_lateral)
                rostral_list.append(bins_rostral)
                volumes_list.append(final_vol)


def _preprocess_dfs(df1: pd.DataFrame, df2: pd.DataFrame):
    df = pd.merge(left=df1, right=df2, left_on="ID", right_on="ID")
    df = df.dropna(axis=1)
    df["ReferenceFrame"] = df["ReferenceFrame"].apply(lambda x: x.title())

    return df


def cluster_corr(corr_array):
    """strategy from Wil Yegelwel on wil.yegelwel.com"""
    import scipy.cluster.hierarchy as sch

    pairwise_distances = sch.distance.pdist(corr_array)
    linkage = sch.linkage(pairwise_distances, method="complete")
    cluster_distance_threshold = pairwise_distances.max() / 2
    idx_to_cluster_array = sch.fcluster(linkage, cluster_distance_threshold, criterion="distance")
    idx = np.argsort(idx_to_cluster_array)
    corr_array = corr_array.copy()

    if isinstance(corr_array, pd.DataFrame):
        return corr_array.iloc[idx, :].T.iloc[idx, :]
    return corr_array[idx, :][:, idx]
