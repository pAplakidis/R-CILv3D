"""Streamlit browser and dataset-wide dashboard for integrated segmentation sources.

Run from the repository root:
    python -m streamlit run sim_to_real/segmentation_data_viewer.py

This module uses the existing IntegratedSegmentationDataset indexing API. Statistics
count indexed image/mask pairs; they do not decode images or count class pixels.
"""

# EXAMPLE USAGE:
# python -m streamlit run sim_to_real/segmentation_viewer.py   --server.address 127.0.0.1   --server.port 8501   --server.headless true

from __future__ import annotations

import csv
import io
import json
from typing import Any

import numpy as np

from sim_to_real import IntegratedSegmentationDataset, SegmentationSource, default_sources
from sim_to_real.integrated_segmentation_dataset import DatasetError


RAW_ID_LABELS: tuple[tuple[int, str, tuple[int, int, int]], ...] = (
    (0, "unlabeled", (0, 0, 0)),
    (1, "ego vehicle", (0, 0, 0)),
    (2, "rectification border", (0, 0, 0)),
    (3, "out of roi", (0, 0, 0)),
    (4, "static", (0, 0, 0)),
    (5, "dynamic", (111, 74, 0)),
    (6, "ground", (81, 0, 81)),
    (7, "road", (128, 64, 128)),
    (8, "sidewalk", (244, 35, 232)),
    (9, "parking", (250, 170, 160)),
    (10, "rail track", (230, 150, 140)),
    (11, "building", (70, 70, 70)),
    (12, "wall", (102, 102, 156)),
    (13, "fence", (190, 153, 153)),
    (14, "guard rail", (180, 165, 180)),
    (15, "bridge", (150, 100, 100)),
    (16, "tunnel", (150, 120, 90)),
    (17, "pole", (153, 153, 153)),
    (18, "polegroup", (153, 153, 153)),
    (19, "traffic light", (250, 170, 30)),
    (20, "traffic sign", (220, 220, 0)),
    (21, "vegetation", (107, 142, 35)),
    (22, "terrain", (152, 251, 152)),
    (23, "sky", (70, 130, 180)),
    (24, "person", (220, 20, 60)),
    (25, "rider", (255, 0, 0)),
    (26, "car", (0, 0, 142)),
    (27, "truck", (0, 0, 70)),
    (28, "bus", (0, 60, 100)),
    (29, "caravan", (0, 0, 90)),
    (30, "trailer", (0, 0, 110)),
    (31, "train", (0, 80, 100)),
    (32, "motorcycle", (0, 0, 230)),
    (33, "bicycle", (119, 11, 32)),
    (34, "roadline", (255, 0, 0)),
    (255, "ignore", (128, 128, 128)),
)
RAW_ID_COLORS = {label_id: color for label_id, _, color in RAW_ID_LABELS}
RAW_ID_NAMES = {label_id: name for label_id, name, _ in RAW_ID_LABELS}


def colorize_raw_ids(labels: np.ndarray) -> np.ndarray:
    """Render a two-dimensional raw-ID label map with the project palette."""
    if labels.ndim != 2:
        raise ValueError(f"raw-ID labels must be two-dimensional, got shape {labels.shape}")
    unknown = set(np.unique(labels).tolist()) - set(RAW_ID_COLORS)
    if unknown:
        raise ValueError(f"unknown raw-ID labels: {sorted(unknown)}")
    rendered = np.empty((*labels.shape, 3), dtype=np.uint8)
    for label_id, color in RAW_ID_COLORS.items():
        rendered[labels == label_id] = color
    return rendered


def undo_image_normalization(image: Any) -> np.ndarray:
    """Convert loader RGB tensor from [-1, 1] to display-ready uint8 HWC."""
    values = image.detach().cpu().permute(1, 2, 0).numpy()
    return np.rint(np.clip((values + 1.0) * 127.5, 0, 255)).astype(np.uint8)


def _source_cache_key(source: SegmentationSource) -> str:
    """Serialize source configuration for stable Streamlit resource-cache identity."""
    return json.dumps(source.config(), sort_keys=True, default=str)


def _source_summary(dataset: IntegratedSegmentationDataset, name: str) -> dict[str, Any]:
    """Count records from the existing index without reading image or mask pixels."""
    paired = len(dataset)
    skipped = len(dataset.skipped)
    candidates = paired + skipped
    return {
        "Dataset": name,
        "Paired samples": paired,
        "Skipped entries": skipped,
        "Indexed candidates": candidates,
        "Pair rate (%)": round(100.0 * paired / candidates, 2) if candidates else 0.0,
        "Status": "Ready",
    }


def _csv_export(rows: list[dict[str, Any]]) -> str:
    """Export summarized counts without introducing an optional pandas dependency."""
    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return output.getvalue()


def _pie_chart(st: Any, rows: list[dict[str, Any]], category: str, amount: str) -> None:
    """Draw a donut chart through Streamlit's built-in Vega-Lite integration."""
    data = [row for row in rows if row[amount] > 0]
    if not data:
        st.info("No nonzero counts to chart.")
        return
    st.vega_lite_chart(
        data,
        {
            "mark": {"type": "arc", "innerRadius": 65, "outerRadius": 155},
            "encoding": {
                "theta": {"field": amount, "type": "quantitative", "stack": True},
                "color": {"field": category, "type": "nominal", "legend": {"title": None}},
                "tooltip": [
                    {"field": category, "type": "nominal"},
                    {"field": amount, "type": "quantitative", "format": ",d"},
                ],
            },
            "view": {"stroke": None},
        },
        use_container_width=True,
    )


def _get_global_stats(
    source_by_name: dict[str, SegmentationSource], load_dataset: Any
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Index sources individually so a missing source cannot hide other datasets."""
    rows: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for name, source in source_by_name.items():
        try:
            rows.append(_source_summary(load_dataset(_source_cache_key(source)), name))
        except (DatasetError, ValueError, OSError) as exc:
            errors[name] = str(exc)
            rows.append({
                "Dataset": name,
                "Paired samples": None,
                "Skipped entries": None,
                "Indexed candidates": None,
                "Pair rate (%)": None,
                "Status": "Unavailable",
            })
    return rows, errors


def _global_metrics(st: Any, rows: list[dict[str, Any]]) -> None:
    available = [row for row in rows if row["Status"] == "Ready"]
    paired = sum(row["Paired samples"] for row in available)
    skipped = sum(row["Skipped entries"] for row in available)
    candidates = paired + skipped
    columns = st.columns(5)
    columns[0].metric("Datasets available", f"{len(available)} / {len(rows)}")
    columns[1].metric("Paired samples", f"{paired:,}")
    columns[2].metric("Skipped entries", f"{skipped:,}")
    columns[3].metric("Indexed candidates", f"{candidates:,}")
    columns[4].metric("Overall pair rate", f"{100 * paired / candidates:.1f}%" if candidates else "N/A")


def _show_errors(st: Any, errors: dict[str, str]) -> None:
    if errors:
        st.warning(f"{len(errors)} source(s) could not be indexed. Their counts are unknown, not zero.")
        with st.expander("Source errors"):
            for name, message in errors.items():
                st.error(f"{name}: {message}")


def _overview_page(st: Any, rows: list[dict[str, Any]], errors: dict[str, str],
                   source_by_name: dict[str, SegmentationSource], load_dataset: Any) -> None:
    st.header("Global dataset overview")
    _global_metrics(st, rows)
    st.caption(
        "Paired samples are usable RGB/segmentation records indexed with skip_unpaired=True. "
        "Indexed candidates = paired samples + skipped entries. "
        "These are index counts, not pixel or semantic-class frequencies."
    )
    st.subheader("Per-dataset statistics")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.download_button(
        "Export CSV", data=_csv_export(rows), file_name="segmentation_dataset_stats.csv",
        mime="text/csv",
    )
    _show_errors(st, errors)

    with st.expander("Detailed source indexing statistics"):
        selected = st.selectbox("Source", tuple(source_by_name), key="stats_source")
        if selected in errors:
            st.error(errors[selected])
        else:
            dataset = load_dataset(_source_cache_key(source_by_name[selected]))
            st.json(dataset.source_stats)
            st.caption(f"Skipped entries for this source: {len(dataset.skipped):,}")


def _charts_page(st: Any, rows: list[dict[str, Any]], errors: dict[str, str]) -> None:
    st.header("Dataset distribution charts")
    _global_metrics(st, rows)
    available = [row for row in rows if row["Status"] == "Ready"]
    paired = sum(row["Paired samples"] for row in available)
    skipped = sum(row["Skipped entries"] for row in available)

    left, right = st.columns(2)
    with left:
        st.subheader("Share of paired samples by dataset")
        _pie_chart(st, [
            {"Dataset": row["Dataset"], "Samples": row["Paired samples"]}
            for row in available
        ], "Dataset", "Samples")
    with right:
        st.subheader("Global paired vs. skipped entries")
        _pie_chart(st, [
            {"Record status": "Paired", "Entries": paired},
            {"Record status": "Skipped", "Entries": skipped},
        ], "Record status", "Entries")

    st.subheader("Per-dataset paired vs. skipped")
    comparison = [
        {"Dataset": row["Dataset"], "Status": status, "Entries": row[key]}
        for row in available
        for status, key in (("Paired", "Paired samples"), ("Skipped", "Skipped entries"))
    ]
    if comparison:
        st.vega_lite_chart(
            comparison,
            {
                "mark": "bar",
                "encoding": {
                    "x": {"field": "Dataset", "type": "nominal", "sort": "-y", "axis": {"labelAngle": -35}},
                    "y": {"field": "Entries", "type": "quantitative", "stack": True},
                    "color": {"field": "Status", "type": "nominal"},
                    "tooltip": [
                        {"field": "Dataset", "type": "nominal"},
                        {"field": "Status", "type": "nominal"},
                        {"field": "Entries", "type": "quantitative", "format": ",d"},
                    ],
                },
            },
            use_container_width=True,
        )
    _show_errors(st, errors)


def _sample_browser_page(st: Any, source_by_name: dict[str, SegmentationSource],
                         load_dataset: Any) -> None:
    st.header("Sample browser")
    selected_name = st.sidebar.selectbox("Dataset", tuple(source_by_name))
    try:
        dataset = load_dataset(_source_cache_key(source_by_name[selected_name]))
    except (DatasetError, ValueError, OSError) as exc:
        st.error(f"Cannot load {selected_name}: {exc}")
        return

    count = len(dataset)
    skipped_count = len(dataset.skipped)
    rgb_column, segmentation_column, details_column = st.columns((4, 4, 2))
    details_column.metric("Records", f"{count:,}")
    details_column.metric("Skipped pairs", f"{skipped_count:,}")
    with details_column.expander("Source indexing details"):
        st.json(dataset.source_stats)
        skipped = dataset.skipped
        if isinstance(skipped, (list, tuple)):
            st.json(list(skipped[:50]))
            if len(skipped) > 50:
                st.caption(f"Showing first 50 of {len(skipped):,} skipped entries")
        else:
            st.json(skipped)

    if count == 0:
        st.warning("Selected source has no paired records.")
        return

    index = int(st.sidebar.number_input(
        "Record index", min_value=0, max_value=count - 1, value=0, step=1
    ))
    try:
        sample = dataset[index]
        labels = sample["label"].squeeze(0).detach().cpu().numpy()
        rgb = undo_image_normalization(sample["image"])
        segmentation = colorize_raw_ids(labels)
    except (DatasetError, ValueError, OSError, IndexError, KeyError) as exc:
        st.error(f"Cannot load record {index}: {exc}")
        return

    details_column.json({"metadata": sample["metadata"], "name": sample["name"]})
    rgb_column.image(rgb, caption="RGB", use_container_width=True)
    segmentation_column.image(segmentation, caption="Raw-ID segmentation", use_container_width=True)
    values, counts = np.unique(labels, return_counts=True)
    details_column.dataframe(
        [
            {"id": int(label_id), "name": RAW_ID_NAMES[int(label_id)],
             "pixels": int(pixel_count)}
            for label_id, pixel_count in zip(values, counts)
        ],
        use_container_width=True,
        hide_index=True,
    )
    details_column.subheader("Raw-ID legend")
    details_column.markdown(
        "".join(
            f'<span style="display:inline-block; width:1rem; height:1rem; margin-right:0.4rem; '
            f'vertical-align:middle; background:rgb({red}, {green}, {blue}); border:1px solid #555;"></span>'
            f'`{label_id}` {name}<br>'
            for label_id, name, (red, green, blue) in RAW_ID_LABELS
        ),
        unsafe_allow_html=True,
    )


def run() -> None:
    """Launch the multi-page integrated-segmentation Streamlit application."""
    import streamlit as st

    st.set_page_config(page_title="Segmentation Data Viewer", layout="wide")
    st.title("Segmentation Data Viewer")
    sources = default_sources()
    source_by_name = {source.source_name: source for source in sources}
    if not source_by_name:
        st.warning("No segmentation sources are configured.")
        return

    @st.cache_resource(show_spinner="Indexing selected dataset...")
    def load_dataset(source_key: str) -> IntegratedSegmentationDataset:
        source = SegmentationSource(**json.loads(source_key))
        return IntegratedSegmentationDataset([source], skip_unpaired=True)

    page = st.sidebar.radio("Page", ("Overview", "Pie charts", "Sample browser"))
    if st.sidebar.button("Reindex datasets", help="Clear cached source indexes and rescan the files"):
        load_dataset.clear()
        st.rerun()

    if page == "Sample browser":
        _sample_browser_page(st, source_by_name, load_dataset)
        return

    with st.spinner("Indexing configured datasets for global statistics..."):
        rows, errors = _get_global_stats(source_by_name, load_dataset)
    if page == "Overview":
        _overview_page(st, rows, errors, source_by_name, load_dataset)
    else:
        _charts_page(st, rows, errors)


if __name__ == "__main__":
    run()

