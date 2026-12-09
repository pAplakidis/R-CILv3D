#!/usr/bin/env python3
"""Streamlit: dataset -> color semantic control -> promptless SCP-Diff -> RGB.

From repository root:
  python -m streamlit run sim_to_real/scp_diff_viewer.py --server.port 8502
"""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image
import streamlit as st
import torch

from contextlib import nullcontext

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim_to_real import IntegratedSegmentationDataset, default_sources
from sim_to_real.scp_diff_data import (
    indexed_splits, official_or_hash_split, describe_pretrained_membership,
    control_from_sample, rgb_from_image,
)
from sim_to_real.scp_diff_model import (
    DEFAULT_WEIGHTS, DEFAULT_WEIGHTS_DIR, DEFAULT_MODEL_CONFIG, REPO_ROOT,
    SamplingOptions, load_model, load_priors, generate_one,
)

st.set_page_config(page_title='SCP-Diff · Single-frame Sim2Real', layout='wide')
st.title('SCP-Diff · Segmentation to realistic RGB')
st.caption('Single frame · raw Cityscapes IDs → RGB semantic hint → SCP-Diff joint prior → DDIM image')


@st.cache_resource(show_spinner='Indexing segmentation pairs…')
def dataset_from_source(source, h: int, w: int, skip_unpaired: bool):
    return IntegratedSegmentationDataset(
        [source], mode='single', output_format='scp_diff', image_size=(h, w),
        skip_unpaired=skip_unpaired, cache_mode='auto',
    )


@st.cache_resource(show_spinner="Loading SCP-Diff model...")
def cached_model(checkpoint: str, config: str, device: str):
    model = load_model(checkpoint, config, device=device, sd_locked=True).eval()

    # SCP-Diff's OpenCLIP encoder stores a separate device string.
    # model.to("cpu") does not update that string automatically.
    if hasattr(model.cond_stage_model, "device"):
        model.cond_stage_model.device = device

    return model, threading.Lock()


@st.cache_resource(show_spinner='Loading spatial-categorical prior statistics…')
def cached_priors(directory: str, prefix: str):
    return load_priors(directory, prefix)


def as_png(image: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(image).save(buf, format='PNG')
    return buf.getvalue()


def available_checkpoints() -> dict[str, str]:
    result = {'Official Cityscapes pretrained': str(DEFAULT_WEIGHTS)}
    for checkpoint in sorted((REPO_ROOT / 'sim_to_real/checkpoints').glob('*.pt')):
        result[f'Fine-tuned: {checkpoint.name}'] = str(checkpoint)
    return result


def summary(sample) -> str:
    raw = sample['label'][0].detach().cpu().numpy()
    vals, counts = np.unique(raw, return_counts=True)
    popular = sorted(zip(vals, counts), key=lambda x: -int(x[1]))[:8]
    return ', '.join(f'{int(v)} ({int(n) / raw.size * 100:.1f}%)' for v, n in popular)


with st.sidebar:
    st.header('Dataset')
    defaults = {s.source_name: s for s in default_sources()}
    source_name = st.selectbox('Source', list(defaults), index=list(defaults).index('cityscapes'))
    source_root = st.text_input('Override dataset root (optional)', value='',
                                help='Leave blank to use sim_to_real/config.py / TESLAPILOT_DATA_ROOT')
    source_label_root = st.text_input('Override converted label root (optional)', value='')
    skip_unpaired = st.checkbox('Skip unpaired samples', value=False)
    resolution_choice = st.selectbox('Resolution (H×W)',
                                     ['512×1024 — official pretrained',
                                      '256×512 — experimental resized prior'], index=0)
    height, width = (512, 1024) if resolution_choice.startswith('512') else (256, 512)
    if height != 512:
        st.warning('Prior statistics are resized: experimental, not paper-equivalent.')
    st.header('Model')
    checkpoint_choices = available_checkpoints()
    checkpoint_key = st.selectbox('Checkpoint', list(checkpoint_choices))
    override_ckpt = st.text_input('Override checkpoint path (optional)', value='')
    checkpoint = override_ckpt or checkpoint_choices[checkpoint_key]
    config = st.text_input('Architecture YAML', value=str(DEFAULT_MODEL_CONFIG))
    stats_directory = st.text_input('Statistics directory', value=str(DEFAULT_WEIGHTS_DIR))
    stats_prefix = st.text_input('Statistics file prefix', value='cityscapes_hr')
    st.header('Partition filter')
    split_seed = st.number_input('Hash split seed (unofficial sources)', value=1337, min_value=0)
    heldout = st.slider('Hash val fraction (unofficial sources)', 0.05, 0.40, 0.10, 0.05)

source = defaults[source_name]
if source_root.strip():
    source = replace(source, root=Path(source_root.strip()))
if source_label_root.strip():
    source = replace(source, label_root=Path(source_label_root.strip()))

try:
    dataset = dataset_from_source(source, height, width, skip_unpaired)
    split_indices = indexed_splits(dataset, seed=int(split_seed), holdout_fraction=float(heldout))
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f'Cannot load source {source_name}: {exc}')
    st.stop()

split_label = st.radio('Sample split', ['train', 'val', 'all'], horizontal=True,
                       format_func=lambda value: {'train': 'Train', 'val': 'Validation', 'all': 'All'}[value])
indices = split_indices['train'] + split_indices['val'] if split_label == 'all' else split_indices[split_label]
query = st.text_input('Filter by filename/key substring', value='').strip().lower()
if query:
    indices = [i for i in indices if query in dataset._items[i]['key'].lower()]
if not indices:
    st.warning('No samples in this split/filter. Change the split or search.')
    st.stop()

st.caption(f'Source: **{source_name}** · Index: {len(dataset):,} pairs · '
           f'Train: {len(split_indices["train"]):,} · Val: {len(split_indices["val"]):,} · '
           f'Currently matching: {len(indices):,}')
index_position = st.number_input('Filtered sample number (zero-based)', min_value=0,
                                 max_value=len(indices)-1, value=0,
                                 key=f'pos-{source_name}-{split_label}-{height}-{query}')
absolute_index = indices[index_position]
record = dataset._items[absolute_index]
split, split_provenance = official_or_hash_split(record, seed=int(split_seed),
                                                 holdout_fraction=float(heldout))

try:
    sample = dataset[absolute_index]
except (OSError, RuntimeError, ValueError) as exc:
    st.error(f'Could not decode selected sample: {exc}')
    st.stop()

st.markdown(f'**{record["key"]}** · split: **{split}** ({split_provenance})')
st.caption(describe_pretrained_membership(record, split, split_provenance))
st.caption('Most frequent raw labels: ' + summary(sample))
real = rgb_from_image(sample['image'])
control = control_from_sample(sample)

with st.expander('Generation settings', expanded=True):
    left, mid, right = st.columns(3)
    with left:
        seed = st.number_input('Random seed', min_value=0, max_value=2**31 - 1, value=4, step=1)
        ddim_steps = st.slider('DDIM sampling steps', 5, 100, 20, step=5)
        diffusion_t = st.slider('Requested diffusion timestep', 1, 999, 799)
    with mid:
        prior_kind = st.selectbox('Initial latent prior', ['joint', 'spatial', 'normal'], index=0)
        control_strength = st.slider('ControlNet strength', 0., 2., 1., 0.05)
        noise_scale = st.slider('Diffusion noise strength', 0., 2., 1., 0.05)
    with right:
        prior_mean = st.slider('Prior latent mean strength', 0., 2., 1., 0.05)
        prior_std = st.slider('Prior latent std scale', 0., 2., 1., 0.05)
        st.caption('Normal prior has no learned mean/std. DDIM eta = 0 for repeatable output.')
    offsets = st.columns(4)
    shifts = tuple(c.slider(f'Latent channel {i} offset', -2., 2., 0., 0.05, key=f'latent-{i}')
                   for i, c in enumerate(offsets))
    if prior_kind == 'normal' and diffusion_t != 999:
        st.warning('Normal prior requires timestep 999; it will be changed to 999.')
    if source.kind != 'cityscapes':
        st.info('Pretrained on Cityscapes; cross-dataset generation is out-of-domain. '
                'Class 34 (roadline) and 255 (void) may be poorly modeled.')
    st.caption('Text prompts are not used. The frozen text encoder receives the empty caption, '
               'and classifier-free text guidance is disabled.')

opts = SamplingOptions(
    seed=int(seed), ddim_steps=int(ddim_steps),
    diffusion_t=999 if prior_kind == 'normal' else int(diffusion_t),
    prior_kind=prior_kind, control_strength=float(control_strength),
    prior_mean_strength=float(prior_mean), prior_std_scale=float(prior_std),
    noise_scale=float(noise_scale), latent_shift=shifts,
    allow_prior_resize=(height != 512),
)
request_signature = (checkpoint, config, stats_directory, stats_prefix,
                     source_name, absolute_index, height, width, repr(opts))

if st.button('Generate with SCP-Diff', type='primary', use_container_width=True):
    if not torch.cuda.is_available():
        st.error('CUDA GPU is not visible to this Python environment.')
    else:
        try:
            with st.spinner('Sampling the image from the semantic mask…'):
                priors = cached_priors(stats_directory, stats_prefix)
                model, lock = cached_model(checkpoint, config, DEVICE)

                precision_context = torch.autocast(device_type="cuda", dtype=torch.float16) if DEVICE == "cuda" else nullcontext()
                with lock, precision_context, torch.inference_mode():
                    generated, info = generate_one(model, sample, priors, opts)
                    # with torch.autocast(device_type='cuda', dtype=torch.float16), torch.inference_mode():
                    #     generated, info = generate_one(model, sample, priors, opts)
            st.session_state['scp_result'] = (request_signature, generated, info)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            st.error('CUDA out of memory. Try 256×512 (experimental prior resizing), '
                     'close competing GPU processes, or use a larger GPU.')
        except Exception as exc:
            st.exception(exc)

result = st.session_state.get('scp_result')
if result is not None and result[0] != request_signature:
    st.info('Settings/sample changed since the last generation. Click Generate to update the result.')

st.subheader('Results')
c1, c2, c3 = st.columns(3)
with c1:
    st.image(control, caption='Semantic control (SCP-Diff colors)', use_container_width=True)
with c2:
    st.image(real, caption='Ground truth real RGB', use_container_width=True)
with c3:
    if result is not None and result[0] == request_signature:
        _, generated, generation_metadata = result
        st.image(generated, caption=f'Generated (seed {seed})', use_container_width=True)
    else:
        st.info('Generate an image to see the model output.')

if result is not None and result[0] == request_signature:
    import json
    st.caption(f'DDIM timestep requested {generation_metadata["requested_t"]}, '
               f'effective {generation_metadata["effective_t"]}; '
               f'{generation_metadata["ddim_steps_used"]} reverse steps used.')
    st.download_button('Download generated PNG', as_png(generated),
                       file_name=f'scpdiff_{source_name}_{absolute_index}_seed{seed}.png',
                       mime='image/png')
    details = {'dataset': source_name, 'record': record,
               'split': split, 'split_provenance': split_provenance,
               'pretrained_membership': describe_pretrained_membership(record, split, split_provenance),
               'checkpoint': checkpoint, 'statistics_directory': stats_directory,
               **generation_metadata}
    st.download_button('Download reproducibility JSON', json.dumps(details, indent=2),
                       file_name=f'scpdiff_{source_name}_{absolute_index}_seed{seed}.json',
                       mime='application/json')
