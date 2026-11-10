from pathlib import Path
from collections import namedtuple


class BasePlotter:
    def __init__(self, root_path: str | Path):
        self.root_path = root_path
        self.file_names = []
        self._explore_folders()

        self.dpi = 100
        self.figsize = (10, 8)
        self.cmap = None

    def _explore_folders(self):
        dir_path = Path(self.root_path)
        file_list = list(dir_path.glob("./*"))
        folders = [file for file in file_list if (file.is_dir()) and ("Statistic" in file.name)]

        self.folders = folders

        for folder in folders:
            self.file_names.append(folder.name)

    def set_kwargs(self, **kwargs):
        if "dpi" in kwargs:
            self.dpi = kwargs["dpi"]
        if "figsize" in kwargs:
            self.figsize = kwargs["figsize"]
        if "figsize" in kwargs:
            self.cmap = kwargs["cmap"]

    def convert_plot_kwargs(self, plot_kwargs):
        figsize = plot_kwargs.pop("figsize", self.figsize)
        dpi = plot_kwargs.pop("dpi", self.dpi)
        x_lim = plot_kwargs.pop("xlim", None)
        y_lim = plot_kwargs.pop("ylim", None)
        fontname = plot_kwargs.pop("fontname", "DejaVu Sans")
        fontstyle = plot_kwargs.pop("fontstyle", "normal")
        fontsize = plot_kwargs.pop("fontsize", "smaller")

        cmap = plot_kwargs.pop("cmap", self.cmap)

        PlotKwargs = namedtuple(
            "PlotKwargs",
            [
                "figsize",
                "dpi",
                "x_lim",
                "y_lim",
                "cmap",
                "fontname",
                "fontstyle",
                "fontsize",
            ],
        )

        plot_kwargs = PlotKwargs(figsize, dpi, x_lim, y_lim, cmap, fontname, fontstyle, fontsize)

        return plot_kwargs
