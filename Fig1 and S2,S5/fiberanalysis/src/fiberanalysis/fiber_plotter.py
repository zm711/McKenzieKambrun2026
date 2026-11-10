from __future__ import annotations
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from .fiberanalysis_new import all_fibers_analysis, cluster_corr
from .plotbase import BasePlotter


class FiberPlotter(BasePlotter):

    """class for fiber analysis"""

    def __init__(self, root_path: str | Path):
        self.depros = []
        self.deplat = []
        self.roslat = []
        self.df3d = []
        self.relative = []
        self.fiber_types = None
        self.genotypes = None
        self.merged_relative_dfs = None
        super().__init__(root_path=root_path)

    def analyze_all_fibers(
        self,
        bin_size_3d: float = 10,
        bin_size_2d: float = 10,
        bin_size_rel: float = 10,
        max_depth: float = 1000,
        max_lateral: float = 1000,
        max_rostral: float = 1000,
        save: bool = True,
        verbose: bool | int = False,
    ):
        """function for analyzing all fibers of datasets
        Parameters
        ----------
        bin_size_3d: float, default: 10
            the bin size to use for generating 3d cubes for dividing the data
        bin_size_2d: float, default: 10
            the bin size to use for generating 2d squares for dividing the data
        bin_size_rel: float, default: 10
            the bin size to use if using multiple depth reference frames to
            approximate non-cartesian friendly surfaces
        max_depth: float, default: 1000
            the range to go over for dividing the data starting from 0 and going
            to the value given by max_depth, this is for the depth dimension
        max_lateral: float, default: 1000
            the range to go over for dividing the data starting from 0 and going
            to the value given by max_lateral, this is for the lateral dimension
        max_rostral: float, default: 1000
            the range to go over for dividing the data starting from 0 and going
            to the value given by max_rostral, this is for the rostral dimension
        save: bool, default: True
            whether to save the data as csv files
        verbose: bool | int, default: False
            The level of verbosity ranging from 0/False for no information, 1 for
            light information, 2/True for graphical outputs, 3 for information at
            each step
        """
        df_list = all_fibers_analysis(
            bin_size_3d,
            bin_size_2d,
            bin_size_rel,
            max_depth,
            max_lateral,
            max_rostral,
            root_path=self.root_path,
            save=save,
            output=True,
            verbose=verbose,
        )

        self.depros = df_list[0]
        self.deplat = df_list[1]
        self.roslat = df_list[2]
        self.df3d = df_list[3]
        self.relative = df_list[4]

    def define_types(self, fiber_types: list[str] | None = None, genotypes: list[str] | None = None):
        """function for defining the fiber types and genotypes that
        are being analyzed

        Parameters
        ----------
        fiber_types: list | None, default: None
            if given a list of fiber types to analyze where each dataset file name
            will be check if it contains one of the fiber_types strings to classify it
        genotypes: list | None, default: None
            if given a list of genotypes to analyze where each dataset file name
            will be check if it contains one of the genotypes strings to classify it"""

        fiber_type_list = []
        genotype_list = []

        for file in self.file_names:
            if fiber_types is not None:
                for fiber_name in fiber_types:
                    if fiber_name.lower() in file.lower():
                        fiber_type_list.append(fiber_name)
            if genotypes is not None:
                for genotype in genotypes:
                    if genotype.lower() in file.lower():
                        genotype_list.append(genotype)

        if fiber_types is not None:
            assert len(self.file_names) == len(
                fiber_type_list
            ), f"{len(self.file_names)} != {len(fiber_type_list)}, \n\n{fiber_type_list}"
            self.fiber_types = fiber_type_list
        if genotypes is not None:
            assert len(self.file_names) == len(
                genotype_list
            ), f"{len(self.file_names)} != {len(genotype_list)}, \n\n{genotype_list}"
            self.genotypes = genotype_list

        relative_df = self.relative
        if self.fiber_types is not None:
            fiber_types = self.fiber_types
        else:
            fiber_types = self.file_names

        if self.genotypes is not None:
            genotypes = self.genotypes
        else:
            genotypes = [i for i in range(len(self.file_names))]

        all_dfs = pd.concat(relative_df)

        fiber_types = np.array(
            [[fiber_types[i]] * relative_df[i].shape[0] for i in range(len(fiber_types)) if relative_df[i] is not None]
        ).flatten()
        genotypes = np.array(
            [[genotypes[i]] * relative_df[i].shape[0] for i in range(len(genotypes)) if relative_df[i] is not None]
        ).flatten()
        all_dfs["Fiber Type"] = fiber_types
        all_dfs["Genotypes"] = genotypes
        all_dfs["FT x G"] = [i for i in zip(fiber_types, genotypes)]

        self.merged_relative_dfs = all_dfs

    def plot_heatmap(
        self,
        vmin: float | None = None,
        vmax: float | None = None,
        title: str | None = None,
        df_type="deplat",
        mask: bool = False,
        plot_kwargs={},
    ):
        """plots heatmaps of each fiber
        Parameters
        ----------
        vmin: float | None, default: None
            minimum value to display, if None it is autocalculated
        vmax: float | None, default: None
            maximum value to display, if None it is autocacluated
        title: str | None, deafult: None
            optional title
        df_type 'deplat', | 'depros' | 'roslat', defualt: 'deplat'
                the type of heatmap to do
        mask: bool, default: False
            mask the unused space for the lateral and depth dimensions
        plot_kwargs: dict, default: {}
            the standard matplotlib kw arguments , eg dpi, figsize"""
        assert len(self.deplat) > 0, "run analyze_all_fibers to use plot_heatmap"

        if df_type == "deplat":
            df_list = self.deplat
        elif df_type == "depros":
            df_list = self.depros
        elif df_type == "roslat":
            df_list = self.roslat
        plot_kwargs = self.convert_plot_kwargs(plot_kwargs)
        permanent_title = title
        for idx, df in enumerate(df_list):
            if title is None:
                permanent_title = f"Fiber ID {self.file_names[idx]}"

            self._plot_heatmap(
                df, vmin=vmin, vmax=vmax, title=permanent_title, df_type=df_type, mask=mask, plot_kwargs=plot_kwargs
            )

    def _plot_heatmap(
        self, df: pd.DataFrame, vmin=None, vmax=None, title=None, df_type="deplat", mask=False, plot_kwargs={}
    ):
        if df_type == "deplat":
            df_pivot = df.pivot(index="Depth3", columns="Lateral", values="NormVols")
            depth_index = df_pivot.any(axis=1)
            max_depth_index = np.flatnonzero(depth_index)[-1]
            depth_index.iloc[max_depth_index + 1 : max_depth_index + 6] = True
            if mask:
                df_pivot_final = df_pivot.loc[depth_index, df_pivot.any(axis=0)]
            else:
                df_pivot_final = df_pivot.loc[depth_index, :]

            y_label = "Depth (um)"
            x_label = "Laterality (um)"
        elif df_type == "roslat":
            df_pivot = df.pivot(index="Rostral", columns="Lateral", values="NormVols")
            df_pivot_final = df_pivot
            y_label = "Rostral (um)"
            x_label = "Laterality (um)"

        elif df_type == "depros":
            df_pivot = df.pivot(index="Depth3", columns="Rostral", values="NormVols")
            df_pivot_final = df_pivot
            y_label = "Depth (um)"
            x_label = "Rostrality (um)"

        else:
            raise ValueError(f"{df_pivot=} and only deplat, roslat, depros are allowed")

        f, ax = plt.subplots(figsize=plot_kwargs.figsize)

        if vmin is None:
            vmin = 0
        if vmax is None:
            vmax = np.max(np.max(df_pivot_final)) / 2.2

        ax = sns.heatmap(
            data=df_pivot_final, vmin=vmin, vmax=vmax, cbar_kws={"label": "Normalized Volumes", "format": "%.2e"}
        )

        ax.set_ylabel(y_label)
        ax.set_xlabel(x_label)

        if title is not None:
            plt.title(f"Heatmap of {title}", weight="bold")
        else:
            plt.title("Heatmap")

        plt.figure(dpi=plot_kwargs.dpi)
        
        plt.show()

    def plot_lineplot(
        self, types: list[str] = ["Depth", "Lats", "Rostral"], hue: str = "Fiber Type", fiber = None, colors = None, plot_kwargs: dict = {}
    ):
        """plot a lineplot of the relative depths, the laterality, and the rostrality of the data
        Parameters
        ----------
        types: list[str], default: ['Depth', 'Lats', 'Rostral']
            the possible strings are 'depth', 'lateral', 'rostral', this list gives which of the
            plots you want to do
        hue: 'Fiber Type' | 'Genotypes', 'FT x G', default: 'Fiber Type'
            the type of hue to use for the sns.lineplot
        plot_kwargs: dict, default: {}
            the standard matplotlib kw arguments , eg dpi, figsize
        """

        try:
            all_dfs = self.merged_relative_dfs
        except AttributeError:
            raise AttributeError("please run define_types first")

        plot_kwargs = self.convert_plot_kwargs(plot_kwargs)
        self._plot_lineplot(df=all_dfs, plot_kwargs=plot_kwargs, types=types, hue=hue, fiber=fiber, colors=colors)

    def _plot_lineplot(self, df, plot_kwargs, types, hue="Fiber Type", fiber=None, colors =None):
        n_plots = len(types)
        sns.set(rc={"legend.frameon": False})
        sns.set_style("white")
        f, ax = plt.subplots(n_plots, 1, figsize=plot_kwargs.figsize)

        if fiber is not None:
            df = df.loc[df['Fiber Type']==fiber]
        for plot in range(n_plots):
            if plot != n_plots - 1:
                remove_x = True
                labels = dict(ylabel="Normalized Volume (V/V)", xlabel=None)
            else:
                labels = dict(ylabel="Normalized Volume (V/V)")
                remove_x = False
            if n_plots > 1:
                axes = ax[plot]
            else:
                axes = ax
            if types[plot].title() == "Depth":
                x_lim = 600
            else:
                x_lim = 1000
            if colors is not None:
                sns.lineplot(ax=axes, data=df, x="Bins", palette=colors, y=f"Norm{types[plot].title()}", hue=hue, errorbar="se")
            else:
                sns.lineplot(ax=axes, data=df, x="Bins", y=f"Norm{types[plot].title()}", hue=hue, errorbar="se")

            axes.tick_params(bottom=True, left=True, which='major', length=10, width=4, labelsize=8)
            axes.set(**labels)
            axes.set_title(f"{types[plot].title()}")
            axes.set_xlim(0,x_lim)
            if remove_x:
                for ind, label in enumerate(axes.get_xticklabels()):
                    label.set_visible(False)
            if plot != 0:
                axes.get_legend().remove()

        sns.despine()
        plt.tight_layout()
        plt.figure(dpi=plot_kwargs.dpi)
        f.savefig(f'lineplot{types[plot]}-{fiber}.eps', transparent=True, format='eps')
        plt.show()

    def plot_piechart(self, data: list[str] = ["fibers", "genotypes", "fxg"], plot_kwargs: dict = {}):
        """plot a pie chart of prevalences of fibers
        Parameters
        ----------
        data: list[str], default: ['fibers', 'genotypes', 'fxg']
            list of strings with possibility of 'fibers', 'genotypes', 'fxg'.
            Which prevalences to plots:
            * 'fibers': for fiber types
            * 'genotypes': for genotypes of animals
            * 'fxg': to separate the genotypes and display fiber type prevalences
        plot_kwargs: dict, default: {}
            the standard matplotlib kw arguments , eg dpi, figsize
        """

        _data = ["fibers", "genotypes", "fxg"]

        try:
            self.merged_relative_dfs
        except AttributeError:
            raise AttributeError("please run define types first")
        for value in data:
            assert value in _data, f"data must be a combo of {_data}"

        plot_kwargs = self.convert_plot_kwargs(plot_kwargs)
        all_dfs = self.merged_relative_dfs
        bins = all_dfs["Bins"].unique()
        n_bins = len(bins)

        if "fibers" in data:
            fibers = all_dfs["Fiber Type"].unique()
            fiber_counts = {}
            for fiber in fibers:
                if all_dfs[all_dfs["Fiber Type"] == fiber].shape[0] / n_bins > 0:
                    fiber_counts[fiber] = all_dfs[all_dfs["Fiber Type"] == fiber].shape[0] / n_bins
            self._plot_piechart(fiber_counts, plot_kwargs)

        if "genotypes" in data:
            genotypes = all_dfs["Genotypes"].unique()
            geno_counts = {}
            for genotype in genotypes:
                if all_dfs[all_dfs["Genotypes"] == genotype].shape[0] / n_bins > 0:
                    geno_counts[genotype] = all_dfs[all_dfs["Genotypes"] == genotype].shape[0] / n_bins
            self._plot_piechart(geno_counts, plot_kwargs)

        if "fxg" in data:
            fibers = all_dfs["Fiber Type"].unique()
            genotypes = all_dfs["Genotypes"].unique()
            for genotype in genotypes:
                all_df_genotype = all_dfs[all_dfs["Genotypes"] == genotype]
                counts = {}
                for fiber in fibers:
                    if all_df_genotype[all_df_genotype["Fiber Type"] == fiber].shape[0] / n_bins > 0:
                        counts[fiber] = all_df_genotype[all_df_genotype["Fiber Type"] == fiber].shape[0] / n_bins
                self._plot_piechart(counts, plot_kwargs)

    def _plot_piechart(self, counts_dict: dict, plot_kwargs):
        wedges = list(counts_dict.keys())
        counts = list(counts_dict.values())
        f, ax = plt.subplots(figsize=plot_kwargs.figsize, dpi=plot_kwargs.dpi)

        ax.pie(
            counts,
            labels=wedges,
            autopct=lambda pct: "{:.1f}%\n(n={:d})".format(pct, int(np.round(pct / 100 * np.sum(counts)))),
            shadow=False,
            startangle=90,
        )
        ax.axis("equal")
        plt.show()

    def plot_corrs(
        self,
        df_type="deplat",
        hue="Fiber Type",
        r2: bool = True,
        sort: bool = True,
        vmax: float | None = None,
        plot_kwargs: dict = {},
        output: bool = False,
    ):
        """plot corr heatmap with linkage to try to cluster fiber types or genotypes
        Parameters
        ----------
        df_type: 'deplat' | 'depros' | 'roslat' | '3d', default: 'deplat'
            the dataframe type to use
        hue: 'Fiber Type' | 'Genotypes'
            the hue to perform the analysis over
        r2: bool, default: True
            Do r^2 score instead
        sort: bool, default: True
            whether to organize the data based on linkage
        vmax: float | None, default: None
            The maximum value
        plot_kwargs: dict, default: {}
            the standard matplotlib kw arguments , eg dpi, figsize
        output: bool, default: False
            whether to return the raw corrlation dataframe

        """

        if df_type == "deplat":
            df_list = self.deplat
        elif df_type == "depros":
            df_list = self.depros
        elif df_type == "roslat":
            df_list = self.roslat
        elif df_type == "3d":
            df_list = self.df3d

        plot_kwargs = self.convert_plot_kwargs(plot_kwargs)

        final_dfs = pd.concat([df["NormVols"] for df in df_list], axis=1)

        if hue == "Fiber Type":
            new_fiber_df = pd.DataFrame()
            for value in range(len(self.fiber_types)):
                new_fiber_df[f"{self.fiber_types[value]}-{value}"] = final_dfs.iloc[:, value]
            pivot_df = new_fiber_df
        elif hue == "Genotypes":
            new_genotype_df = pd.DataFrame()
            for value in range(len(self.genotypes)):
                new_genotype_df[f"{self.genotypes[value]}-{value}"] = final_dfs.iloc[:, value]
            pivot_df = new_genotype_df
        else:
            raise ValueError("hue can be Fiber Type or Genotypes")

        corr_df = pivot_df.corr()

        self._plot_corrs(corr_df, r2, vmax, sort, plot_kwargs)

        if output:
            return corr_df

    def _plot_corrs(self, df, r2, vmax, sort, plot_kwargs):
        if sort:
            sorted_df = cluster_corr(df)
        else:
            sorted_df = df

        if r2:
            final_data = np.square(sorted_df)
            cbar_label = "R2 Score"
            vmin = 0
        else:
            final_data = sorted_df
            cbar_label = "R Score"
            vmin = None

        if vmax is None:
            value_max = np.sort(final_data.values)[0, -2:][0]
            if vmin is None:
                vmin = -value_max
        else:
            value_max = vmax
            if vmin is None:
                vmin = -value_max

        mask = final_data == 1

        f, ax = plt.subplots(figsize=plot_kwargs.figsize)
        ax = sns.heatmap(
            data=final_data, mask=mask, cmap=plot_kwargs.cmap, vmin=vmin, vmax=value_max, cbar_kws={"label": cbar_label}
        )

        # plt.title(plot_kwargs.title)
        plt.figure(dpi=plot_kwargs.dpi)
        f.savefig(fname='corr_heatmap.eps', transparent=True, format='eps', dpi=300)
        plt.show()
