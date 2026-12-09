"""Streamlit dashboard for multi-source segmentation-to-RGB training data.

From the repository root:
    python -m streamlit run sim_to_real/segmentation_data_viewer.py

Place segmentation_data_viewer_utils.py beside this file. No changes are needed
in IntegratedSegmentationDataset. Global indexing is cheap; *pixel statistics*
are opt-in, computed at native mask resolution, and cached to disk.
"""

# EXAMPLE USAGE:
# python -m streamlit run sim_to_real/segmentation_viewer.py   --server.address 127.0.0.1   --server.port 8501   --server.headless true

from __future__ import annotations

from collections import Counter
import csv
import io
import json
from typing import Any

import numpy as np

from sim_to_real import IntegratedSegmentationDataset, SegmentationSource, default_sources
from sim_to_real.integrated_segmentation_dataset import DatasetError
from sim_to_real.segmentation_data_viewer_utils import (
    RAW_ID_LABELS,
    RAW_ID_NAMES,
    RAW_ID_COLORS,
    analyze_dataset,
    cooccurrence_summary,
    colorize_raw_ids,
    image_distribution,
    image_summary,
    label_summary,
    load_analysis,
    source_cache_key,
    RGB_HISTOGRAM_CHANNELS,
    rgb_chunk_count,
    load_rgb_chunk,
    analyze_rgb_chunk,
    rgb_histogram_summary,
    rgb_histogram_chart_rows,
)


def _csv(rows: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    return out.getvalue()


def _download(st: Any, label: str, rows: list[dict[str, Any]], filename: str) -> None:
    st.download_button(label, data=_csv(rows), file_name=filename, mime="text/csv")


def _pct(numerator: int | float, denominator: int | float) -> float:
    return 100 * numerator / denominator if denominator else 0.0


def _distribution_chart(
    st: Any,
    entries: list[dict[str, Any]],
    *,
    chart_type: str,
    category: str = "Category",
    value: str = "Count",
    top_n: int = 0,
    value_format: str = ",d",
    unit: str = "",
) -> None:
    """Draw counts and explicitly calculated percentages with selectable chart types."""
    pairs = [(str(row[category]), float(row[value])) for row in entries if row.get(value) is not None]
    # Histograms use a natural bin order supplied by the analysis utility.
    # Pie and bar comparisons rank by count, to surface dominant categories.
    if chart_type != "Histogram":
        pairs = sorted(pairs, key=lambda x: -x[1])
    if top_n and len(pairs) > top_n:
        remainder = sum(x[1] for x in pairs[top_n:])
        pairs = pairs[:top_n] + [("Other", remainder)]
    denominator = sum(v for _, v in pairs)
    if not denominator:
        st.info("No nonzero counts to chart.")
        return
    data = []
    for i, (name, amount) in enumerate(pairs):
        percent = _pct(amount, denominator)
        data.append({
            "Category": name, "Count": amount, "Percent": percent,
            # Preserve the full stacking order even for tiny invisible text labels;
            # filtering the text layer would re-stack slices in the wrong places.
            "PercentLabel": f"{percent:.1f}%" if percent >= 3 else "",
            "Legend": f"{name} · {percent:.1f}%",
            "Order": i,
            "CountLabel": f"{amount:,.0f}{unit} · {percent:.1f}%",
        })
    if chart_type == "Table":
        st.dataframe([{"Category": d["Category"], "Count": int(d["Count"]),
                       "Percent (%)": round(d["Percent"], 2)} for d in data],
                     hide_index=True, use_container_width=True)
        return

    tooltip = [
        {"field": "Category", "type": "nominal"},
        {"field": "Count", "type": "quantitative", "format": value_format},
        {"field": "Percent", "type": "quantitative", "format": ".2f", "title": "Share (%)"},
    ]
    if chart_type in ("Donut", "Pie"):
        # Legend always shows percentages, including tiny slices that cannot fit text.
        spec = {
            "height": 360,
            "layer": [
                {
                    "mark": {"type": "arc", "innerRadius": 85 if chart_type == "Donut" else 0,
                             "outerRadius": 160},
                    "encoding": {
                        "theta": {"field": "Count", "type": "quantitative", "stack": True},
                        "color": {"field": "Legend", "type": "nominal",
                                  "scale": {"scheme": "tableau20"},
                                  "legend": {"title": None, "labelLimit": 230}},
                        "order": {"field": "Order", "type": "quantitative"},
                        "tooltip": tooltip,
                    },
                },
                {
                    "mark": {"type": "text", "radius": 122, "fontSize": 12,
                             "fontWeight": "bold", "fill": "white"},
                    "encoding": {
                        "theta": {"field": "Count", "type": "quantitative", "stack": True},
                        "text": {"field": "PercentLabel", "type": "nominal"},
                        "order": {"field": "Order", "type": "quantitative"},
                    },
                },
            ],
            "view": {"stroke": None},
        }
    elif chart_type in ("Horizontal bar", "Vertical bar", "Histogram"):
        horizontal = chart_type == "Horizontal bar"
        cats = [d["Category"] for d in data]
        categorical = {"field": "Category", "type": "nominal", "sort": cats,
                       "axis": {"title": None, "labelLimit": 185}}
        numeric = {"field": "Count", "type": "quantitative", "title": "Count"}
        enc = {"y": categorical, "x": numeric} if horizontal else {"x": categorical, "y": numeric}
        axis_label = {"angle": -35, "labelLimit": 130} if not horizontal else None
        if axis_label:
            enc["x"]["axis"] = {**enc["x"]["axis"], "labelAngle": -35}
        label_enc = {**enc, "text": {"field": "CountLabel", "type": "nominal"}}
        spec = {
            "height": min(950, max(330, len(data) * 28)) if horizontal else 400,
            "layer": [
                {"mark": "bar", "encoding": {**enc, "tooltip": tooltip}},
                {"mark": {"type": "text", "align": "left" if horizontal else "center",
                          "baseline": "middle" if horizontal else "bottom",
                          "dx": 5 if horizontal else 0, "dy": 0 if horizontal else -4,
                          "fontSize": 10}, "encoding": label_enc},
            ],
            "view": {"stroke": None},
        }
    else:
        raise ValueError(f"Unknown chart style: {chart_type}")
    st.vega_lite_chart(data, spec, use_container_width=True)


def _metric_bar(
    st: Any, rows: list[dict[str, Any]], *, field: str, chart_type: str, top_n: int,
) -> None:
    sorted_rows = sorted(rows, key=lambda r: -r[field])[:top_n]
    data = [{
        "Class": f"{r['ID']}: {r['Label']}", "Metric": r[field],
        "Images": r["Images containing label"],
        "Image prevalence (%)": r["Image prevalence (%)"],
        "Pixels": r["Pixels"],
        "Valid-pixel share (%)": r["Valid-pixel share (%)"],
        "All-pixel share (%)": r["All-pixel share (%)"],
        "Mean image area (%)": r["Mean image area (%)"],
        "Display": f"{r[field]:,.2f}%" if "(%)" in field else f"{r[field]:,}",
    } for r in sorted_rows]
    if chart_type == "Table":
        st.dataframe(sorted_rows, hide_index=True, use_container_width=True)
        return
    horizontal = chart_type == "Horizontal bar"
    cats = [row["Class"] for row in data]
    cat_enc = {"field": "Class", "type": "nominal", "sort": cats,
               "axis": {"title": None, "labelLimit": 195}}
    val_enc = {"field": "Metric", "type": "quantitative", "title": field}
    enc = {"y": cat_enc, "x": val_enc} if horizontal else {"x": cat_enc, "y": val_enc}
    if not horizontal:
        enc["x"]["axis"] = {"labelAngle": -55, "labelLimit": 130}
    spec = {
        "height": max(340, min(900, 27 * len(data))) if horizontal else 450,
        "layer": [
            {"mark": "bar", "encoding": {**enc, "tooltip": [
                {"field": "Class"}, {"field": "Metric", "format": ",.3f"},
                {"field": "Images", "format": ",d"},
                {"field": "Image prevalence (%)", "format": ".2f"},
                {"field": "Pixels", "format": ",d"},
                {"field": "Valid-pixel share (%)", "format": ".2f"},
                {"field": "Mean image area (%)", "format": ".2f"},
            ]}},
            {"mark": {"type": "text", "align": "left" if horizontal else "center",
                      "baseline": "middle" if horizontal else "bottom",
                      "dx": 4 if horizontal else 0,
                      "dy": 0 if horizontal else -4, "fontSize": 10},
             "encoding": {**enc, "text": {"field": "Display", "type": "nominal"}}},
        ],
        "view": {"stroke": None},
    }
    st.vega_lite_chart(data, spec, use_container_width=True)


def _source_summary(dataset: Any, name: str) -> dict[str, Any]:
    paired, skipped = len(dataset), len(dataset.skipped)
    return {
        "Dataset": name,
        "Paired samples": paired,
        "Share of paired (%)": 0.0,
        "Skipped entries": skipped,
        "Indexed candidates": paired + skipped,
        "Pair rate (%)": round(_pct(paired, paired + skipped), 2),
        "Status": "Ready",
    }


def _index_all(source_by_name: dict[str, Any], loader: Any, revision: int) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for name, source in source_by_name.items():
        try:
            rows.append(_source_summary(loader(source_cache_key(source), revision), name))
        except (DatasetError, ValueError, OSError, KeyError) as exc:
            errors[name] = str(exc)
            rows.append({"Dataset": name, "Paired samples": None, "Share of paired (%)": None,
                         "Skipped entries": None, "Indexed candidates": None,
                         "Pair rate (%)": None, "Status": "Unavailable"})
    total = sum(row["Paired samples"] or 0 for row in rows)
    for row in rows:
        if row["Status"] == "Ready":
            row["Share of paired (%)"] = round(_pct(row["Paired samples"], total), 2)
    return rows, errors


def _global_metrics(st: Any, rows: list[dict[str, Any]]) -> None:
    available = [r for r in rows if r["Status"] == "Ready"]
    paired = sum(r["Paired samples"] for r in available)
    skipped = sum(r["Skipped entries"] for r in available)
    cols = st.columns(5)
    cols[0].metric("Datasets available", f"{len(available)} / {len(rows)}")
    cols[1].metric("Paired images", f"{paired:,}")
    cols[2].metric("Skipped records", f"{skipped:,}")
    cols[3].metric("Indexed candidates", f"{paired + skipped:,}")
    cols[4].metric("Pair rate", f"{_pct(paired, paired + skipped):.2f}%" if paired + skipped else "N/A")


def _errors(st: Any, errors: dict[str, str]) -> None:
    if errors:
        st.warning(f"{len(errors)} dataset(s) are unavailable: their counts are unknown, not zero.")
        with st.expander("Unavailable dataset details"):
            for name, reason in errors.items():
                st.error(f"{name}: {reason}")


def _overview(st: Any, rows: list[dict[str, Any]], errors: dict[str, str],
              sources: dict[str, Any], loader: Any, revision: int) -> None:
    st.header("Dataset overview")
    _global_metrics(st, rows)
    st.caption("Based on the lazy index (RGB/mask pairs). The index does not decode image pixels. "
               "Pairing and skip counts describe discovery, not pixel-content validation.")
    st.dataframe(rows, hide_index=True, use_container_width=True)
    _download(st, "Export dataset counts CSV", rows, "dataset_counts.csv")
    _errors(st, errors)
    with st.expander("Raw source indexing statistics"):
        selected = st.selectbox("Dataset", list(sources), key="overview_dataset")
        if selected in errors:
            st.error(errors[selected])
        else:
            ds = loader(source_cache_key(sources[selected]), revision)
            st.json({"source_stats": ds.source_stats, "skipped_count": len(ds.skipped),
                     "cache_path": str(ds.cache_path)})


def _datasets_charts(st: Any, rows: list[dict[str, Any]], errors: dict[str, str]) -> None:
    st.header("Dataset distribution")
    _global_metrics(st, rows)
    valid = [r for r in rows if r["Status"] == "Ready"]
    if not valid:
        _errors(st, errors)
        return
    style = st.selectbox("Chart view", ["Donut", "Pie", "Horizontal bar", "Vertical bar", "Table"], key="dataset_style")
    comparison = st.selectbox("Dataset metric", ["Paired samples", "Skipped entries", "Indexed candidates"],
                              key="dataset_metric")
    st.subheader(f"{comparison} by dataset")
    _distribution_chart(st, [{"Category": r["Dataset"], "Count": r[comparison]} for r in valid],
                        chart_type=style)
    st.caption("Percentages here sum to 100% across the available datasets; they describe the selected metric.")
    st.subheader("Global paired vs. skipped records")
    totals = [
        {"Category": "Paired", "Count": sum(r["Paired samples"] for r in valid)},
        {"Category": "Skipped", "Count": sum(r["Skipped entries"] for r in valid)},
    ]
    _distribution_chart(st, totals, chart_type=style)
    st.subheader("Per-dataset pairing statistics")
    st.dataframe([{k: r[k] for k in ("Dataset", "Paired samples", "Skipped entries", "Pair rate (%)", "Share of paired (%)")}
                  for r in valid], hide_index=True, use_container_width=True)
    _errors(st, errors)


def _cached_scans(sources: dict[str, Any], loader: Any, revision: int,
                  limit: int) -> tuple[list[dict[str, Any]], list[str]]:
    scans: list[dict[str, Any]] = []
    missing: list[str] = []
    for name, source in sources.items():
        try:
            ds = loader(source_cache_key(source), revision)
            cached = load_analysis(ds, limit)
            if cached is None:
                missing.append(name)
            else:
                scans.append(cached)
        except (DatasetError, ValueError, OSError, KeyError):
            missing.append(name)
    return scans, missing


def _analysis_sidebar(st: Any, sources: dict[str, Any], loader: Any, revision: int) -> int:
    st.sidebar.divider()
    st.sidebar.subheader("Mask / label analysis")
    st.sidebar.caption("These controls scan semantic masks, not RGB pixels. "
                       "The Image analysis page has separate RGB histogram controls. "
                       "Statistics are cached under sim_to_real/.cache/.")
    limit = int(st.sidebar.number_input("Max images per dataset (0 = all)", min_value=0,
                                        value=0, step=500, key="analysis_limit"))
    selected = st.sidebar.multiselect("Sources to analyze", list(sources),
                                     default=list(sources), key="analysis_sources")
    force = st.sidebar.checkbox("Recompute existing analysis", value=False, key="analysis_force")
    if st.sidebar.button("Analyze selected masks", disabled=not selected, type="primary"):
        overall = st.progress(0, text="Preparing mask analysis...")
        outcomes = []
        for position, name in enumerate(selected):
            try:
                ds = loader(source_cache_key(sources[name]), revision)
                cached = None if force else load_analysis(ds, limit)
                if cached is not None:
                    outcomes.append(f"{name}: reused cache ({cached['analyzed_images']:,} images)")
                else:
                    def on_progress(done: int, total: int, *, start: int = position, label: str = name) -> None:
                        ratio = (start + done / max(total, 1)) / len(selected)
                        overall.progress(min(1.0, ratio),
                                         text=f"{label}: {done:,}/{total:,} masks analyzed")
                    result = analyze_dataset(ds, limit=limit, progress=on_progress, save=True)
                    outcomes.append(f"{name}: {result['analyzed_images']:,} analyzed; "
                                    f"{result['failed_images']:,} failed")
            except (DatasetError, ValueError, OSError, KeyError) as exc:
                outcomes.append(f"{name}: ERROR: {exc}")
            overall.progress((position + 1) / len(selected), text=f"Completed {position + 1}/{len(selected)} source(s)")
        st.session_state["last_analysis_outcomes"] = outcomes
        st.rerun()
    return limit


def _scans_status(st: Any, scans: list[dict[str, Any]], missing: list[str]) -> bool:
    if "last_analysis_outcomes" in st.session_state:
        with st.expander("Last scan results", expanded=False):
            st.text("\n".join(st.session_state["last_analysis_outcomes"]))
    if missing:
        st.info("No cached mask analysis for: " + ", ".join(missing) +
                ". Use **Analyze selected masks** in the sidebar. "
                "Missing datasets are excluded from the following statistics.")
    if not scans:
        st.warning("No mask scans found for the selected sampling limit. Start an analysis from the sidebar.")
        return False
    analyzed = sum(a["analyzed_images"] for a in scans)
    attempted = sum(a["attempted"] for a in scans)
    indexed = sum(a["indexed_pairs"] for a in scans)
    cols = st.columns(4)
    cols[0].metric("Analyzed sources", len(scans))
    cols[1].metric("Successful images", f"{analyzed:,}")
    cols[2].metric("Read failures", f"{attempted - analyzed:,}")
    cols[3].metric("Indexed images in scanned sources", f"{indexed:,}")
    if attempted < indexed or attempted != analyzed:
        st.warning(f"Partial analysis: {attempted:,}/{indexed:,} indexed pairs attempted; "
                   f"{analyzed:,} successfully decoded. Percentages use successful images only, "
                   "not all indexed samples. Do not report the estimates as exact whole-dataset totals.")
    else:
        st.success("Complete scan for the analyzed sources (no mask-read failures).")
    return True


def _choose_scans(st: Any, scans: list[dict[str, Any]], *, key: str) -> list[dict[str, Any]]:
    options = ["All analyzed datasets"] + [a["source"] for a in scans]
    selected = st.selectbox("Dataset filter", options, key=key)
    return scans if selected == options[0] else [a for a in scans if a["source"] == selected]


def _rgb_histogram_panel(st: Any, sources: dict[str, Any], loader: Any, revision: int) -> None:
    """Independent, resumable RGB pixel analysis without touching mask scan caches."""
    st.subheader("RGB intensity histograms")
    st.caption(
        "Native RGB values (0–255), before model normalization or resizing. "
        "Unlike the mask statistics below, this analysis actually decodes RGB images. "
        "Each nonoverlapping chunk is cached separately and can be scanned on demand."
    )

    scope = st.radio("Compare", ["All datasets (pooled)", "Compare datasets",
                                 "Single dataset", "Compare chunks"],
                     horizontal=True, key="rgb_scope")
    if scope in ("Single dataset", "Compare chunks"):
        name = st.selectbox("Dataset", list(sources), key="rgb_source")
        selected_names = [name]
    else:
        selected_names = st.multiselect("Datasets", list(sources), default=list(sources),
                                        key="rgb_sources")
    if not selected_names:
        st.info("Select at least one source for RGB analysis.")
        return

    with st.expander("Scan settings (change these to create a different histogram cache)", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            limit = int(st.number_input("Max RGB images per dataset (0 = all)",
                                        min_value=0, step=500, value=0, key="rgb_limit"))
        with c2:
            chunk_size = int(st.number_input("Images per chunk", min_value=1, max_value=50000,
                                             value=250, step=250, key="rgb_chunk_size"))
        with c3:
            pixel_stride = st.selectbox("Native-pixel sampling stride", [1, 2, 4, 8, 16],
                                        index=2, key="rgb_stride",
                                        help="1 = every pixel; 4 = every fourth row and column (1/16 of pixels). "
                                             "Sampling does not resize or interpolate the image.")
        st.caption("A max-image limit uses evenly spaced dataset indices. Chunks contain successive "
                   "records *within that selected index sequence*, not time windows or drives.")

    datasets: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for name in selected_names:
        try:
            datasets[name] = loader(source_cache_key(sources[name]), revision)
        except (DatasetError, ValueError, OSError, KeyError) as exc:
            failures[name] = str(exc)
    if failures:
        with st.expander("Unavailable RGB sources", expanded=True):
            for name, message in failures.items():
                st.error(f"{name}: {message}")
    if not datasets:
        return

    chunk_counts = {name: rgb_chunk_count(ds, chunk_size=chunk_size, limit=limit)
                    for name, ds in datasets.items()}
    max_chunks = max(chunk_counts.values(), default=0)
    if not max_chunks:
        st.warning("No indexed images in the selected dataset(s).")
        return
    selection = st.selectbox("Chunk selection", ["All chunks", "One chunk", "Chunk range"],
                             index=1, key="rgb_chunk_selection")
    if selection == "All chunks":
        start_chunk, last_chunk = 0, max_chunks - 1
    elif selection == "One chunk":
        start_chunk = int(st.number_input("Chunk number (zero-based)", min_value=0,
                                          max_value=max_chunks - 1, value=0, key="rgb_chunk_number"))
        last_chunk = start_chunk
    else:
        a, b = st.columns(2)
        with a:
            start_chunk = int(st.number_input("First chunk (inclusive)", min_value=0,
                                              max_value=max_chunks - 1, value=0, key="rgb_chunk_start"))
        with b:
            last_chunk = int(st.number_input("Last chunk (inclusive)", min_value=start_chunk,
                                             max_value=max_chunks - 1,
                                             value=start_chunk, key="rgb_chunk_end"))

    targets = {name: range(start_chunk, min(last_chunk + 1, n))
               for name, n in chunk_counts.items()}
    requested = sum(len(indices) for indices in targets.values())
    selected_images = sum(max(0, min((last_chunk + 1) * chunk_size,
                                      min(len(ds), limit) if limit else len(ds))
                              - start_chunk * chunk_size)
                          for ds in datasets.values())
    st.caption(f"Requested: **{requested:,} chunks** covering up to **{selected_images:,} indexed images** "
               f"across {len(datasets)} dataset(s). "
               "The initial scan is optional; cached chunks display immediately.")

    recompute = st.checkbox("Recompute cached RGB chunks", value=False, key="rgb_force")
    if st.button("Analyze selected RGB chunks", type="primary", key="rgb_analyze"):
        bar = st.progress(0.0, text="Preparing RGB scan...")
        finished = 0
        statuses = []
        for name, indices in targets.items():
            ds = datasets[name]
            for chunk in indices:
                existing = None if recompute else load_rgb_chunk(
                    ds, chunk, chunk_size=chunk_size, pixel_stride=pixel_stride, limit=limit
                )
                if existing is None:
                    try:
                        def callback(done: int, total: int, *, label: str = name, number: int = chunk) -> None:
                            bar.progress(min(1.0, (finished + done / max(total, 1)) / max(requested, 1)),
                                         text=f"{label}, chunk {number}: {done:,}/{total:,} RGB images")
                        result = analyze_rgb_chunk(ds, chunk, chunk_size=chunk_size,
                                                   pixel_stride=pixel_stride, limit=limit,
                                                   progress=callback)
                        statuses.append(f"{name} chunk {chunk}: {result['images']} images, "
                                        f"{result['failed']} read failures")
                    except (OSError, ValueError, RuntimeError, TypeError, IndexError) as exc:
                        statuses.append(f"{name} chunk {chunk}: ERROR {exc}")
                finished += 1
                bar.progress(finished / max(requested, 1),
                             text=f"RGB analysis: {finished:,}/{requested:,} chunks processed")
        st.session_state["rgb_results"] = statuses[-100:]
        st.rerun()
    if "rgb_results" in st.session_state:
        with st.expander("Last RGB scan outcomes"):
            st.text("\n".join(st.session_state["rgb_results"]))

    chunks: dict[str, list[dict[str, Any]]] = {}
    coverage_rows = []
    missing = 0
    for name, indices in targets.items():
        ds = datasets[name]
        cached: list[dict[str, Any]] = []
        for chunk in indices:
            data = load_rgb_chunk(ds, chunk, chunk_size=chunk_size,
                                  pixel_stride=pixel_stride, limit=limit)
            if data is not None:
                cached.append(data)
        chunks[name] = cached
        missing += len(indices) - len(cached)
        stats = rgb_histogram_summary(cached)
        coverage_rows.append({"Dataset": name, "Cached / requested chunks": f"{len(cached):,} / {len(indices):,}",
                              **stats})
    if missing:
        st.warning(f"Only {requested - missing:,}/{requested:,} requested RGB chunks are cached. "
                   "Plots below describe **cached chunks only**, NOT the whole source(s). "
                   "Click Analyze selected RGB chunks for complete coverage of the selected range.")
    populated = {name: values for name, values in chunks.items() if values}
    if not populated:
        st.info("No RGB histogram chunks have been scanned for these settings. "
                "Click **Analyze selected RGB chunks** above to generate them.")
        return

    if scope == "Compare chunks":
        single_name = next(iter(populated))
        selected_chunks = populated[single_name]
        if len(selected_chunks) > 16:
            st.warning("Chunk comparison displays at most 16 lines. Narrow the chunk range "
                       "to compare more specific sections; the summary still includes every cached chunk.")
            selected_chunks = selected_chunks[:16]
        groups = {f"{single_name} · chunk {item['chunk']}": [item] for item in selected_chunks}
    elif scope == "Compare datasets":
        groups = populated
    else:
        groups = {scope if scope == "All datasets (pooled)" else next(iter(populated)):
                  [c for source_chunks in populated.values() for c in source_chunks]}

    left, middle, right = st.columns(3)
    with left:
        channel_option = st.selectbox("Channels", ["RGB", "Red", "Green", "Blue", "Luma (BT.709)"],
                                      index=0, key="rgb_channels")
    with middle:
        weighting = st.selectbox("Normalization", ["Pixel-weighted", "Equal-image-weighted"],
                                 key="rgb_weighting")
    with right:
        bin_width = st.selectbox("Intensity bin width", [1, 2, 4, 8, 16, 32],
                                 index=0, key="rgb_bins")
    chart_view = st.selectbox("RGB chart view", ["Line", "Area", "Bar", "Heatmap", "Table"],
                              key="rgb_chart_view")
    channels = ("Red", "Green", "Blue") if channel_option == "RGB" else (channel_option,)
    data = rgb_histogram_chart_rows(groups, channels=channels,
                                    bin_width=bin_width, weighting=weighting)
    if not data:
        st.warning("No RGB pixels were successfully sampled from these cached chunks.")
        st.dataframe(coverage_rows, hide_index=True, use_container_width=True)
        return
    if chart_view == "Table":
        st.dataframe(data, hide_index=True, use_container_width=True)
    else:
        legend_by_channel = len(groups) == 1
        color = ({"field": "Channel", "type": "nominal",
                  "scale": {"domain": list(RGB_HISTOGRAM_CHANNELS),
                            "range": ["#ef4444", "#22c55e", "#3b82f6", "#9ca3af"]}}
                 if legend_by_channel else
                 {"field": "Series", "type": "nominal", "scale": {"scheme": "category20"}})
        tooltip = ["Series", "Channel", "Bin",
                   {"field": "Sampled pixels", "type": "quantitative", "format": ",d"},
                   {"field": "Share (%)", "type": "quantitative", "format": ".5f"}]
        if chart_view == "Heatmap":
            spec = {"mark": "rect", "height": max(220, min(600, len(groups) * len(channels) * 28)),
                    "encoding": {
                        "x": {"field": "Intensity", "type": "ordinal", "axis": {"labelAngle": 0,
                                                                                   "title": "RGB intensity (bin start)"}},
                        "y": {"field": "Series", "type": "nominal", "title": None},
                        "color": {"field": "Share (%)", "type": "quantitative",
                                  "scale": {"scheme": "viridis"}}, "tooltip": tooltip}}
            if len(channels) > 1:
                spec["encoding"]["y"] = {"field": "Channel", "type": "nominal"} if len(groups) == 1 else spec["encoding"]["y"]
                if len(groups) > 1:
                    st.info("For an interpretable heatmap comparing datasets/chunks, select one channel.")
        else:
            mark = ({"type": "line", "strokeWidth": 2.2} if chart_view == "Line"
                    else {"type": "area", "opacity": 0.25, "line": True} if chart_view == "Area"
                    else {"type": "bar", "opacity": 0.55})
            spec = {
                "height": 435, "mark": mark,
                "encoding": {
                    "x": {"field": "Intensity", "type": "quantitative", "scale": {"domain": [0, 255]},
                          "axis": {"title": "RGB intensity (0–255)"}},
                    "y": {"field": "Share (%)", "type": "quantitative", "axis": {
                        "title": "Share per intensity bin (%)"}},
                    "color": color,
                    "tooltip": tooltip,
                },
            }
            # Maintain separate lines for the same channel in dataset/chunk comparisons.
            if not legend_by_channel:
                spec["encoding"]["detail"] = {"field": "Series", "type": "nominal"}
        st.vega_lite_chart(data, spec, use_container_width=True)

    st.caption("Each channel sums to 100% across its 256 bins before rounding. "
               "Pixel-weighted = sampled pixel frequency; equal-image-weighted = mean of "
               "individual-image normalized histograms. Comparisons normalize each dataset/chunk "
               "independently. Luma uses BT.709 coefficients on RGB pixel values.")
    st.subheader("RGB scan coverage and brightness statistics")
    st.dataframe(coverage_rows, hide_index=True, use_container_width=True)
    merged = rgb_histogram_summary([chunk for values in populated.values() for chunk in values])
    metrics = st.columns(4)
    metrics[0].metric("Analyzed RGB images", f"{merged['Analyzed images']:,}")
    metrics[1].metric("Sampled pixels", f"{merged['Sampled pixels']:,}")
    metrics[2].metric("Mean luma / 255", f"{merged['Mean luma']:.1f}")
    metrics[3].metric("Dark pixels (<64)", f"{merged['Dark pixels (%)']:.1f}%")
    _download(st, "Export RGB histogram CSV", data, "rgb_intensity_histograms.csv")
    _download(st, "Export RGB coverage CSV", coverage_rows, "rgb_scan_coverage.csv")
    with st.expander("Chunk-level RGB report and errors"):
        chunk_rows = []
        read_errors = []
        for name, items in populated.items():
            for chunk in items:
                chunk_rows.append({"Dataset": name, "Chunk": chunk["chunk"],
                                   "Sampled-index start": chunk["range_start"],
                                   "Sampled-index end (exclusive)": chunk["range_end"],
                                   **rgb_histogram_summary([chunk])})
                for e in chunk.get("errors", []):
                    read_errors.append({"Dataset": name, "Chunk": chunk["chunk"], **e})
        st.dataframe(chunk_rows, hide_index=True, use_container_width=True)
        _download(st, "Export chunk summary CSV", chunk_rows, "rgb_chunk_summary.csv")
        if read_errors:
            st.error(f"{len(read_errors):,} RGB image read failures (up to 100 per chunk recorded)")
            st.dataframe(read_errors[:100], hide_index=True, use_container_width=True)
            _download(st, "Export RGB scan errors CSV", read_errors, "rgb_errors.csv")


def _image_analysis(st: Any, scans: list[dict[str, Any]], missing: list[str],
                    sources: dict[str, Any], loader: Any, revision: int) -> None:
    st.header("Image distribution analysis")
    _rgb_histogram_panel(st, sources, loader, revision)
    st.divider()
    st.subheader("Image metadata and semantic diversity")
    if not scans:
        st.info("The image-metadata and semantic-diversity section needs a separate mask scan. "
                "Use **Analyze selected masks** in the sidebar. The RGB histograms above "
                "can be used independently.")
        return
    if not _scans_status(st, scans, missing):
        return
    st.caption("Image headers and file sizes are read from original files. Resolution is not the "
               "256×512 training resize. Semantic diversity uses converted raw-ID masks.")
    rows = image_summary(scans)
    st.subheader("Per-dataset image characteristics")
    st.dataframe(rows, hide_index=True, use_container_width=True)
    _download(st, "Export image summary CSV", rows, "image_summary.csv")
    selected = _choose_scans(st, scans, key="image_dataset_filter")
    left, right = st.columns(2)
    with left:
        metric = st.selectbox("Distribution", ["Resolution (W×H)", "Aspect ratio", "Pixel resolution",
                                                "RGB file size", "Image format", "Number of semantic labels",
                                                "Valid-pixel percentage"], key="image_metric")
    with right:
        view = st.selectbox("Chart view", ["Histogram", "Horizontal bar", "Donut", "Pie", "Table"], key="image_style")
    categories = image_distribution(selected, metric)
    total_categories = len(categories)
    # Group rare resolutions/formats to keep charts readable while retaining a full export.
    if metric == "Resolution (W×H)" and total_categories > 16:
        st.caption("Visualization shows the 15 most frequent resolutions plus Other. CSV includes all resolutions.")
    _distribution_chart(st, categories, chart_type=view, category="Category", value="Images",
                        top_n=15 if metric == "Resolution (W×H)" else 0)
    st.caption("Shares in the graph are percentages of successfully analyzed images in the selected source(s).")
    _download(st, "Export full distribution CSV", [
        {"Category": r["Category"], "Images": r["Images"],
         "Image share (%)": round(_pct(r["Images"], sum(a["analyzed_images"] for a in selected)), 3)}
        for r in categories], "image_distribution.csv")
    with st.expander("Per-image report (preview and CSV)"):
        name = st.selectbox("Source for individual images", [a["source"] for a in selected], key="image_export_source")
        chosen = next(a for a in selected if a["source"] == name)
        per_image = [{k: v for k, v in image.items() if k != "class_pixels"} for image in chosen["images"]]
        st.dataframe(per_image[:300], hide_index=True, use_container_width=True)
        st.caption(f"Showing up to 300 of {len(per_image):,} images. CSV includes all successfully scanned images for this source.")
        _download(st, "Export per-image metadata CSV", per_image, f"{name}_images.csv")
    with st.expander("Failed image/mask scans"):
        errors = [{"Dataset": a["source"], **e} for a in selected for e in a["errors"]]
        if errors:
            st.dataframe(errors[:100], hide_index=True, use_container_width=True)
            _download(st, "Export all failed records CSV", errors, "failed_mask_scans.csv")
        else:
            st.success("No decoding failures in selected scans.")


def _label_analysis(st: Any, scans: list[dict[str, Any]], missing: list[str]) -> None:
    st.header("Semantic-label analysis")
    if not _scans_status(st, scans, missing):
        return
    st.caption("All labels are in your unified Cityscapes-style RAW-ID space (not trainIds). "
               "Presence and area statistics come from original-resolution masks, after per-source label conversion.")
    selected = _choose_scans(st, scans, key="label_dataset_filter")
    full = label_summary(selected)
    analyzed = sum(a["analyzed_images"] for a in selected)
    valid = sum(a["valid_pixels"] for a in selected)
    all_pixels = sum(a["total_pixels"] for a in selected)
    if not analyzed:
        st.warning("All attempted masks failed to decode for the selected source(s).")
        return
    cols = st.columns(4)
    cols[0].metric("Analyzed images", f"{analyzed:,}")
    cols[1].metric("Valid pixels", f"{valid:,}")
    cols[2].metric("Ignored pixels (255)", f"{all_pixels - valid:,}")
    cols[3].metric("Ignore fraction", f"{_pct(all_pixels - valid, all_pixels):.2f}%")
    st.subheader("Image prevalence and pixel coverage")
    st.caption("Image prevalence = images with class / successfully analyzed images. "
               "Valid-pixel share = class pixels / all non-255 pixels. "
               "All-pixel share includes ignored pixels in the denominator. "
               "Mean image area gives every image equal weight (avoids high-resolution bias). "
               "Image-prevalence percentages do NOT sum to 100%, because labels co-occur.")
    show_ignore = st.checkbox("Include ignore class (255) in chart", value=False, key="label_ignore")
    show_zero = st.checkbox("Include labels absent from the scan", value=False, key="label_zero")
    chart_rows = [r for r in full if (show_ignore or r["ID"] != 255) and
                  (show_zero or r["Images containing label"] > 0)]
    metric = st.selectbox("Statistic to visualize", ["Image prevalence (%)", "Images containing label",
                                                        "Valid-pixel share (%)", "All-pixel share (%)",
                                                        "Mean image area (%)", "Pixels"],
                          key="label_metric")
    if metric in ("Image prevalence (%)", "Images containing label"):
        view_choices = ["Horizontal bar", "Vertical bar", "Table", "Pie", "Donut"]
    elif metric == "Mean image area (%)":
        # Per-image means are not additive; a pie would silently re-normalize
        # values and hide the true semantic area percentages.
        view_choices = ["Horizontal bar", "Vertical bar", "Table"]
    else:
        view_choices = ["Donut", "Pie", "Horizontal bar", "Vertical bar", "Table"]
    view = st.selectbox("Chart view", view_choices, key="label_style")
    top_n = st.slider("Maximum labels on chart", 5, len(RAW_ID_LABELS), 20, key="label_topn")
    if view in ("Pie", "Donut"):
        if metric in ("Image prevalence (%)", "Images containing label"):
            st.warning("Classes can overlap within an image. This pie shows the share of all "
                       "**class occurrences**, NOT the percentage of images containing each class. "
                       "Use bar charts for the actual per-class image-prevalence percentage.")
            data = [{"Category": f"{r['ID']}: {r['Label']}", "Count": r["Images containing label"]}
                    for r in sorted(chart_rows, key=lambda r: -r["Images containing label"])[:top_n]]
        else:
            if metric == "Valid-pixel share (%)" and show_ignore:
                st.caption("Ignore ID 255 has zero valid-pixel share and therefore no slice.")
            st.caption("Pie percentages describe the composition of the classes **shown**. "
                       "For full pixel composition, increase Maximum labels to show all classes.")
            data = [{"Category": f"{r['ID']}: {r['Label']}", "Count": r["Pixels"]}
                    for r in sorted(chart_rows, key=lambda r: -r["Pixels"])[:top_n]
                    if metric != "Valid-pixel share (%)" or r["ID"] != 255]
        _distribution_chart(st, data, chart_type=view)
    else:
        _metric_bar(st, chart_rows, field=metric, chart_type=view, top_n=top_n)
    st.subheader("Complete label statistics")
    st.dataframe(full, hide_index=True, use_container_width=True)
    _download(st, "Export label statistics CSV", full, "class_frequency.csv")

    st.subheader("Class prevalence across datasets")
    st.caption("Each cell represents percentage of successfully analyzed images from THAT dataset containing the class.")
    per_source: list[dict[str, Any]] = []
    for scan in scans:
        for row in label_summary([scan], include_zero=False):
            if row["ID"] != 255 and row["Images containing label"]:
                per_source.append({
                    "Dataset": scan["source"], "Class": f"{row['ID']}: {row['Label']}",
                    "Prevalence (%)": row["Image prevalence (%)"],
                    "Images": row["Images containing label"],
                })
    if per_source:
        heatmap_labels = [f"{r['ID']}: {r['Label']}" for r in sorted(full, key=lambda r: -r["Images containing label"])
                          if r["ID"] != 255][:20]
        st.vega_lite_chart([r for r in per_source if r["Class"] in heatmap_labels], {
            "mark": "rect",
            "height": 560,
            "encoding": {
                "x": {"field": "Dataset", "type": "nominal", "axis": {"labelAngle": -30}},
                "y": {"field": "Class", "type": "nominal", "sort": heatmap_labels},
                "color": {"field": "Prevalence (%)", "type": "quantitative",
                          "scale": {"scheme": "blues", "domain": [0, 100]}},
                "tooltip": ["Dataset", "Class", {"field": "Prevalence (%)", "format": ".2f"},
                            {"field": "Images", "format": ",d"}],
            },
        }, use_container_width=True)
        _download(st, "Export per-dataset class prevalence CSV", per_source, "per_dataset_class_prevalence.csv")

    with st.expander("Class co-occurrence heatmap"):
        st.caption("Percentage of analyzed images containing BOTH classes. The diagonal is image prevalence.")
        top = st.slider("Number of classes", 5, 20, 12, key="cooccurrence_top")
        frequent = [r["ID"] for r in sorted(full, key=lambda r: -r["Images containing label"])
                    if r["ID"] not in (0, 255)][:top]
        matrix = cooccurrence_summary(selected, frequent)
        st.vega_lite_chart(matrix, {
            "mark": "rect", "height": 450,
            "encoding": {
                "x": {"field": "Label X", "type": "nominal", "axis": {"labelAngle": -45}},
                "y": {"field": "Label Y", "type": "nominal"},
                "color": {"field": "Image prevalence (%)", "type": "quantitative",
                          "scale": {"scheme": "viridis", "domain": [0, 100]}},
                "tooltip": ["Label X", "Label Y", {"field": "Images", "format": ",d"},
                            {"field": "Image prevalence (%)", "format": ".2f"}],
            },
        }, use_container_width=True)
        _download(st, "Export co-occurrence CSV", matrix, "class_cooccurrence.csv")


def _research_report(st: Any, rows: list[dict[str, Any]], scans: list[dict[str, Any]],
                     missing: list[str]) -> None:
    st.header("Paper-ready dataset report")
    st.caption("Descriptive statistics for the semantic-mask → realistic-RGB translation dataset. "
               "Use these numbers to document domain coverage and class imbalance, not as evidence of image realism.")
    _global_metrics(st, rows)
    if not _scans_status(st, scans, missing):
        return
    per_dataset = image_summary(scans)
    per_labels = label_summary(scans)
    indexed = sum(a["indexed_pairs"] for a in scans)
    attempted = sum(a["attempted"] for a in scans)
    decoded = sum(a["analyzed_images"] for a in scans)
    total_pixels = sum(a["total_pixels"] for a in scans)
    valid_pixels = sum(a["valid_pixels"] for a in scans)
    present_classes = [r for r in per_labels if r["Images containing label"] and r["ID"] not in (0, 255)]
    rare_classes = sorted([r for r in present_classes if r["Image prevalence (%)"] < 1],
                          key=lambda r: r["Image prevalence (%)"])
    st.subheader("Methodology summary")
    st.markdown(
        f"- **Analyzed sources:** {len(scans)}. **Indexed pairs:** {indexed:,}. "
        f"**Attempted masks:** {attempted:,}. **Successfully analyzed masks:** {decoded:,}.\n"
        f"- **Successful-scan coverage:** {_pct(decoded, indexed):.2f}% of indexed pairs "
        f"within these analyzed sources.\n"
        f"- **Pixels examined:** {total_pixels:,}, with {_pct(valid_pixels, total_pixels):.2f}% "
        f"non-ignored (raw ID ≠ 255).\n"
        f"- **Observed semantic classes:** {len(present_classes)} (excluding 0 and 255). "
        f"**Rare classes:** {len(rare_classes)} occur in fewer than 1% of successfully scanned images."
    )
    if attempted < indexed or attempted != decoded:
        st.warning("Scan is sampled or has failed mask reads. Numbers below describe analyzed images only; "
                   "do not present them as exact whole-dataset class totals.")
    st.subheader("Image characteristics by source")
    st.dataframe(per_dataset, hide_index=True, use_container_width=True)
    st.subheader("Image prevalence (frequent classes)")
    common = [r for r in sorted(per_labels, key=lambda r: -r["Images containing label"])
              if r["ID"] not in (0, 255) and r["Images containing label"]][:12]
    _metric_bar(st, common, field="Image prevalence (%)", chart_type="Horizontal bar", top_n=12)
    st.subheader("Long-tail labels")
    if rare_classes:
        st.dataframe(rare_classes, hide_index=True, use_container_width=True)
    else:
        st.info("No observed semantic classes below 1% image prevalence in the scanned data.")
    _download(st, "Export image-report CSV", per_dataset, "paper_image_stats.csv")
    _download(st, "Export label-report CSV", per_labels, "paper_label_stats.csv")
    st.subheader("Additional analyses worth adding for the paper")
    st.markdown(
        "**High-priority next steps:** Measure cross-domain semantic coverage (source vs. target), "
        "evaluate train/validation/test leakage using sequence or drive IDs, and compare "
        "real/synthetic outputs with paired semantic consistency metrics (e.g. mIoU under a frozen parser). "
        "For visual fidelity, measure FID/KID with fixed splits and record exactly which image "
        "preprocessing was used.\n\n"
        "**Useful extensions:** Scene-level and per-class image-area distributions, "
        "weather/time-of-day tags when trustworthy metadata exists, per-drive/camera coverage, "
        "spatial label-position heatmaps, native-resolution vs. training-resolution class loss, "
        "and class-conditional FID/KID or segmentation consistency for rare road users. "
        "Do not infer scene or weather conditions from filenames unless the source metadata supports it."
    )


def _sample_browser(st: Any, sources: dict[str, Any], loader: Any, revision: int) -> None:
    st.header("Sample browser")
    name = st.sidebar.selectbox("Dataset", list(sources), key="sample_name")
    try:
        ds = loader(source_cache_key(sources[name]), revision)
    except (DatasetError, ValueError, OSError) as exc:
        st.error(f"Cannot load {name}: {exc}")
        return
    if not len(ds):
        st.warning("Dataset has no paired records")
        return
    index = int(st.sidebar.number_input("Record index", min_value=0, max_value=len(ds) - 1,
                                        value=0, step=1))
    show_overlay = st.sidebar.checkbox("Show RGB / mask overlay", value=False)
    opacity = st.sidebar.slider("Mask overlay opacity", 0.0, 1.0, 0.5, 0.05,
                                disabled=not show_overlay)
    try:
        item = ds[index]
        labels = item["label"].squeeze(0).detach().cpu().numpy()
        image = item["image"].detach().cpu().permute(1, 2, 0).numpy()
        rgb = np.rint(np.clip((image + 1.0) * 127.5, 0, 255)).astype(np.uint8)
        mask = colorize_raw_ids(labels)
    except (DatasetError, ValueError, OSError, IndexError, KeyError, RuntimeError) as exc:
        st.error(f"Cannot load {index}: {exc}")
        return
    cols = st.columns((4, 4, 2))
    cols[0].image(rgb, caption="RGB", use_container_width=True)
    cols[1].image(mask, caption="Unified Cityscapes-style raw IDs (NOT trainIds)",
                  use_container_width=True)
    if show_overlay:
        blend = np.rint((1 - opacity) * rgb.astype(float) + opacity * mask.astype(float)).astype(np.uint8)
        st.image(blend, caption=f"Mask overlay ({opacity:.0%})", use_container_width=True)
    cols[2].metric("Records", f"{len(ds):,}")
    cols[2].metric("Skipped records", f"{len(ds.skipped):,}")
    cols[2].json({"metadata": item["metadata"], "name": item["name"]})
    ids, counts = np.unique(labels, return_counts=True)
    pixel_total = labels.size
    class_table = [
        {"Raw ID": int(label_id), "Label": RAW_ID_NAMES.get(int(label_id), "UNKNOWN"),
         "Pixels": int(n), "Image pixels (%)": round(_pct(int(n), pixel_total), 2)}
        for label_id, n in zip(ids, counts)
    ]
    st.subheader("Labels in the selected image")
    st.dataframe(class_table, hide_index=True, use_container_width=True)
    _distribution_chart(st, [{"Category": f"{r['Raw ID']}: {r['Label']}", "Count": r["Pixels"]}
                             for r in class_table], chart_type=st.selectbox("Pixel chart view",
                             ["Horizontal bar", "Donut", "Pie", "Vertical bar", "Table"], key="single_style"))
    with st.expander("Raw-ID legend"):
        st.markdown("".join(
            f'<span style="display:inline-block;width:1rem;height:1rem;margin-right:0.4rem;'
            f'vertical-align:middle;background:rgb({r},{g},{b});border:1px solid #555"></span>'
            f'`{label_id}` {label_name}  \n'
            for label_id, label_name, (r, g, b) in RAW_ID_LABELS
        ), unsafe_allow_html=True)
    with st.expander("Source indexing details"):
        st.json({"stats": ds.source_stats, "skipped_first_30": ds.skipped[:30]})


def run() -> None:
    import streamlit as st

    st.set_page_config(page_title="Segmentation Data Viewer", layout="wide")
    st.title("Segmentation Data Viewer")
    sources = {source.source_name: source for source in default_sources()}
    if not sources:
        st.error("No segmentation sources configured in default_sources().")
        return

    @st.cache_resource(show_spinner="Indexing selected dataset...")
    def load_dataset(source_key: str, revision: int) -> IntegratedSegmentationDataset:
        source = SegmentationSource(**json.loads(source_key))
        return IntegratedSegmentationDataset(
            [source], skip_unpaired=True,
            cache_mode="refresh" if revision else "auto",
            mode="single",
        )

    if "index_revision" not in st.session_state:
        st.session_state["index_revision"] = 0
    page = st.sidebar.radio("Page", (
        "Overview", "Dataset distribution", "Image analysis", "Label analysis",
        "Paper report", "Sample browser",
    ))
    if st.sidebar.button("Reindex datasets", help="Force rediscovery of RGB/mask pairs; invalidates scan caches"):
        st.session_state["index_revision"] += 1
        load_dataset.clear()
        st.rerun()
    revision = st.session_state["index_revision"]

    if page == "Sample browser":
        _sample_browser(st, sources, load_dataset, revision)
        return

    if page in ("Overview", "Dataset distribution", "Paper report"):
        rows, errors = _index_all(sources, load_dataset, revision)
    if page == "Overview":
        _overview(st, rows, errors, sources, load_dataset, revision)
    elif page == "Dataset distribution":
        _datasets_charts(st, rows, errors)
    else:
        limit = _analysis_sidebar(st, sources, load_dataset, revision)
        with st.spinner("Checking existing analysis caches..."):
            scans, missing = _cached_scans(sources, load_dataset, revision, limit)
        if page == "Image analysis":
            _image_analysis(st, scans, missing, sources, load_dataset, revision)
        elif page == "Label analysis":
            _label_analysis(st, scans, missing)
        else:
            _research_report(st, rows, scans, missing)


if __name__ == "__main__":
    run()
