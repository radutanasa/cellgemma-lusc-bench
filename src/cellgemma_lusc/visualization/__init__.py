"""Publication-ready Figures 1-5 and Tables 1-3 suite for `cellgemma-lusc-bench`."""

from cellgemma_lusc.visualization.figures import (
    render_figure_1,
    render_figure_2,
    render_figure_3,
    render_figure_4,
    render_figure_5,
)
from cellgemma_lusc.visualization.loader import PaperArtifacts, load_paper_artifacts
from cellgemma_lusc.visualization.style import (
    DEFAULT_EXPORT_FORMATS,
    OKABE_ITO,
    OKABE_ITO_CYCLE,
    add_panel_label,
    apply_publication_style,
    save_figure,
    style_axis,
)
from cellgemma_lusc.visualization.tables import (
    build_table_1_catalog,
    build_table_2_performance,
    build_table_3_deployment,
    dataframe_to_latex_booktabs,
    dataframe_to_markdown,
    write_table_formats,
)

__all__ = [
    "DEFAULT_EXPORT_FORMATS",
    "OKABE_ITO",
    "OKABE_ITO_CYCLE",
    "PaperArtifacts",
    "add_panel_label",
    "apply_publication_style",
    "build_table_1_catalog",
    "build_table_2_performance",
    "build_table_3_deployment",
    "dataframe_to_latex_booktabs",
    "dataframe_to_markdown",
    "load_paper_artifacts",
    "render_figure_1",
    "render_figure_2",
    "render_figure_3",
    "render_figure_4",
    "render_figure_5",
    "save_figure",
    "style_axis",
    "write_table_formats",
]
