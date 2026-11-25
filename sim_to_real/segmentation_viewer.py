"""Streamlit browser for one selected integrated segmentation source."""

from __future__ import annotations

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


def colorize_raw_ids(labels: np.ndarray) -> np.ndarray:
    """Render a two-dimensional raw-ID label map with project palette."""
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
    """Convert loader RGB tensor from ``[-1, 1]`` to display-ready uint8 HWC."""
    values = image.detach().cpu().permute(1, 2, 0).numpy()
    return np.rint(np.clip((values + 1.0) * 127.5, 0, 255)).astype(np.uint8)


def _source_cache_key(source: SegmentationSource) -> str:
    """Serialize source configuration for Streamlit resource-cache identity."""
    return json.dumps(source.config(), sort_keys=True, default=str)


def run() -> None:
    """Launch interactive one-source dataset browser."""
    import streamlit as st

    st.set_page_config(page_title="Segmentation Data Viewer", layout="wide")
    st.title("Segmentation Data Viewer")
    sources = default_sources()
    source_by_name = {source.source_name: source for source in sources}
    selected_name = st.sidebar.selectbox("Dataset", tuple(source_by_name))
    selected_source = source_by_name[selected_name]

    @st.cache_resource(show_spinner="Indexing selected dataset...")
    def load_dataset(source_key: str) -> IntegratedSegmentationDataset:
        source = SegmentationSource(**json.loads(source_key))
        return IntegratedSegmentationDataset([source])

    try:
        dataset = load_dataset(_source_cache_key(selected_source))
    except (DatasetError, ValueError) as exc:
        st.error(f"Cannot load {selected_name}: {exc}")
        return

    count = len(dataset)
    skipped_count = len(dataset.skipped)
    rgb_column, segmentation_column, details_column = st.columns((4, 4, 2))
    details_column.metric("Records", count)
    details_column.metric("Skipped pairs", skipped_count)
    details_column.json({"source_stats": dataset.source_stats, "skipped": dataset.skipped})
    if count == 0:
        st.warning("Selected source has no paired records.")
        return

    index = int(st.sidebar.number_input("Record index", min_value=0, max_value=count - 1, value=0, step=1))
    try:
        sample = dataset[index]
        labels = sample["label"].squeeze(0).detach().cpu().numpy()
        rgb = undo_image_normalization(sample["image"])
        segmentation = colorize_raw_ids(labels)
    except (DatasetError, ValueError) as exc:
        st.error(f"Cannot load record {index}: {exc}")
        return

    details_column.json({"metadata": sample["metadata"], "name": sample["name"]})
    rgb_column.image(rgb, caption="RGB", use_container_width=True)
    segmentation_column.image(segmentation, caption="Raw-ID segmentation", use_container_width=True)
    values, counts = np.unique(labels, return_counts=True)
    details_column.dataframe(
        [{"id": int(label_id), "name": dict((item[0], item[1]) for item in RAW_ID_LABELS)[int(label_id)],
          "pixels": int(pixel_count)} for label_id, pixel_count in zip(values, counts)],
        use_container_width=True,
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


if __name__ == "__main__":
    run()
