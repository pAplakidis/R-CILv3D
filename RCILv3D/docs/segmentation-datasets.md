# Segmentation Datasets

## Scope

This contract covers local exploration only. `explore_datasets.ipynb` reads mounted images and masks, converts source labels only in memory, and writes no labels, images, manifests, or data exports.

Mounted roots:

| Dataset | Root | Observed layout and pair key |
| --- | --- | --- |
| comma10k | `/media/pavlos/HDD1/Datasets/comma10k` | Default family only: `imgs/<filename>.png` with direct `masks/<filename>.png`; key is filename stem. Optional `imgs2/masks2` and `imgsd/masksd` families exist but are never implicitly mixed. |
| A2D2 | `/media/pavlos/HDD1/Datasets/audi-A2D2` | `<scene>/camera/<camera>/<timestamp>_camera_<camera-id>_<frame>.png` matches direct `<scene>/label/<camera>/<timestamp>_label_<camera-id>_<frame>.png`; key includes scene, camera directory, and frame stem. Palette is `class_list.json`. |
| Cityscapes | `/media/pavlos/HDD1/Datasets/TeslaPilot/cityscapes` | `leftImg8bit_trainvaltest/leftImg8bit/<split>/<city>/*_leftImg8bit.png` matches `gtFine_trainvaltest/gtFine/<split>/<city>/*_gtFine_labelIds.png`; key is split/city/frame. |
| Waymo local conversion | `/media/pavlos/HDD1/Datasets/TeslaPilot/waymo` | `leftImg8bit/<split>/<city>/*_leftImg8bit.png` matches direct `gtFine/<split>/<city>/*_gtFine_labelIds.png`; key is split/city/frame. |
| KITTI-360 | `/home/pavlos/Dev/CILv3D/data/KITTI-360` | Official lists: `data_2d_semantics/train/2013_05_28_drive_{train,val}_frames.txt`. RGB: `data_2d_raw/<drive>/image_<camera>/data_rect/<frame>.png`. Camera 00 masks: `data_2d_semantics/train/<drive>/image_00/semantic/<frame>.png`; camera 01 masks: `data_2d_semantics_image_01/data_2d_semantics/train/<drive>/image_01/semantic/<frame>.png`. Key: `kitti360/<partition>/<drive>/image_<camera>/<frame>`. |

Layouts above are sampled observations of mounted data, not claims that every official download, split, or scene is present. Discovery is mask-first, checks each direct RGB counterpart, reports missing RGB paths, rejects duplicate keys, and has an explicit candidate budget. It never pairs independently sorted lists.

## Target IDs

Target values are raw Cityscapes `labelIds`, not train IDs. Cityscapes and local Waymo `*_labelIds.png` masks remain identity values in memory, including `255`. Standard raw IDs `0` through `33` retain Cityscapes meanings. ID `34` is project custom `roadline`; it is not a standard Cityscapes class. `255` is ignore sentinel. Eventual training-label remapping is outside this contract and must be explicit.

Unknown source colors and every source pixel with alpha below 255 map to `255`. Diagnostics show ignored pixel count, transparent pixel count, unknown-color pixel count, and unknown colors. No nearest-color matching is permitted. Cityscapes `255` remains `255` rather than becoming background.

## comma10k Policy

Default source family is only `imgs` plus `masks`.

| comma10k source label | Source color | Target raw ID | Policy |
| --- | --- | --- | --- |
| road | `#402020` | 7 | Lossy highway-data heuristic. |
| lane markings | `#ff0000` | 34 | Project custom roadline. |
| undrivable | `#808060` | 0 | Treat as unlabeled/background. |
| movable | `#00ff66` | 26 | Lossy highway-data heuristic: car. |
| my car | `#cc00ff` | 1 | Cityscapes ego vehicle. |
| movable in my car | `#00ccff` | 0 | Interior-only label, if encountered. |

Comma road and movable mappings intentionally lose source semantics. ID 34 represents markings where official Cityscapes has no roadline label; its absence in Cityscapes masks is not a negative roadline annotation.

## A2D2 Policy

Source color names below exactly match mounted `class_list.json`. Every listed source class has a disposition. Mappings only use unambiguous broad equivalents; ambiguous classes are ignored rather than guessed. Color aliases are resolved dynamically through `class_list.json` by source class name.

| A2D2 source class | Target raw ID | Disposition |
| --- | ---: | --- |
| Car 1 | 26 | car |
| Car 2 | 26 | car |
| Car 3 | 26 | car |
| Car 4 | 26 | car |
| Bicycle 1 | 33 | bicycle |
| Bicycle 2 | 33 | bicycle |
| Bicycle 3 | 33 | bicycle |
| Bicycle 4 | 33 | bicycle |
| Pedestrian 1 | 24 | person |
| Pedestrian 2 | 24 | person |
| Pedestrian 3 | 24 | person |
| Truck 1 | 27 | truck |
| Truck 2 | 27 | truck |
| Truck 3 | 27 | truck |
| Small vehicles 1 | 255 | ambiguous vehicle type |
| Small vehicles 2 | 255 | ambiguous vehicle type |
| Small vehicles 3 | 255 | ambiguous vehicle type |
| Traffic signal 1 | 19 | traffic light |
| Traffic signal 2 | 19 | traffic light |
| Traffic signal 3 | 19 | traffic light |
| Traffic sign 1 | 20 | traffic sign |
| Traffic sign 2 | 20 | traffic sign |
| Traffic sign 3 | 20 | traffic sign |
| Utility vehicle 1 | 255 | ambiguous vehicle type |
| Utility vehicle 2 | 255 | ambiguous vehicle type |
| Sidebars | 255 | no safe Cityscapes equivalent |
| Speed bumper | 7 | drivable road surface |
| Curbstone | 255 | curb has no raw Cityscapes label |
| Solid line | 34 | project custom roadline |
| Irrelevant signs | 255 | ignored source category |
| Road blocks | 255 | ambiguous obstacle |
| Tractor | 255 | ambiguous vehicle type |
| Non-drivable street | 0 | unlabeled/background policy |
| Zebra crossing | 34 | project custom roadline |
| Obstacles / trash | 255 | ambiguous obstacle |
| Poles | 17 | pole |
| RD restricted area | 255 | no safe Cityscapes equivalent |
| Animals | 255 | no Cityscapes raw class |
| Grid structure | 255 | no safe Cityscapes equivalent |
| Signal corpus | 255 | ambiguous support/object |
| Drivable cobblestone | 7 | drivable road surface |
| Electronic traffic | 255 | ambiguous traffic object |
| Slow drive area | 7 | drivable road surface |
| Nature object | 21 | vegetation |
| Parking area | 9 | parking |
| Sidewalk | 8 | sidewalk |
| Ego car | 1 | ego vehicle |
| Painted driv. instr. | 34 | project custom roadline |
| Traffic guide obj. | 255 | ambiguous guide object |
| Dashed line | 34 | project custom roadline |
| RD normal street | 7 | road |
| Sky | 23 | sky |
| Buildings | 11 | building |
| Blurred area | 255 | unusable annotation |
| Rain dirt | 255 | unusable annotation |
| Unknown palette color | 255 | visible diagnostic; no nearest-color fallback |
| Transparent source pixel | 255 | visible diagnostic |

## Batch Converters

Standalone scripts live in `segmentation-converters/`; they use only Python stdlib, NumPy, and Pillow. Run them from any directory. They do not import `RCILv3D`.

```bash
python segmentation-converters/convert_comma10k.py --source-root /media/pavlos/HDD1/Datasets/comma10k --output-root /exports/comma10k
python segmentation-converters/convert_comma10k.py --source-root /media/pavlos/HDD1/Datasets/comma10k --output-root /exports/comma-road --family road
python segmentation-converters/convert_a2d2.py --source-root /media/pavlos/HDD1/Datasets/audi-A2D2 --output-root /exports/a2d2
python segmentation-converters/convert_cityscapes.py --source-root /media/pavlos/HDD1/Datasets/TeslaPilot/cityscapes --splits train val
python segmentation-converters/convert_waymo.py --source-root /media/pavlos/HDD1/Datasets/TeslaPilot/waymo --splits train val
python segmentation-converters/convert_kitti360.py --source-root /home/pavlos/Dev/CILv3D/data/KITTI-360 --output-root /exports/kitti360 --partitions train val --cameras 00
```

All scripts default `--source-root` to mounted paths recorded in this document; pass `--source-root` to override them. `comma10k` default `road` family is `imgs/masks`; `--family second` selects `imgs2/masks2`, and `--family driver` selects `imgsd/masksd`. A2D2 can restrict discovery with `--scenes ...` and `--cameras ...`; otherwise it scans matching scene label directories. Cityscapes and Waymo default to `train val`; `test` is opt-in because it normally has no labels.

Comma and A2D2 require `--output-root`, which must be outside source root. They write labels only, preserving each source mask's path relative to source root: comma output is `OUTPUT_ROOT/masks/<filename>` and A2D2 output is `OUTPUT_ROOT/<scene>/label/<camera>/<filename>`. Output never overwrites a destination. Existing output must be valid single-channel target IDs, source-sized, and pixel-identical to expected conversion; then it is recorded as `reused`.

Cityscapes and local Waymo are validators only: they validate existing raw `*_labelIds.png` masks in place and never copy or create labels. RGB/RGBA masks are rejected semantically even if their values look valid. Valid target values are exactly `0..34` and `255`; source `255` remains `255`.

All scripts build independent RGB and mask key maps, include dataset context in keys, reject duplicate keys, and compare key sets. Default behavior fails on every RGB-only or mask-only input. `--skip-unpaired` excludes only those missing-counterpart entries, while malformed masks, duplicate keys, dimensions, mapping mismatch, and invalid IDs still fail. Skipped reasons appear in a manifest when one is written and always appear in summary counts.

Comma/A2D2 preflight full selected scope before any output directory or mask write: pairing, source dimensions, exact palette conversion, destination collisions, and existing labels. PNG replacement is atomic per label. Disk failures can still leave a partial output set; rerunning verifies prior labels and resumes safely. `--dry-run` writes neither masks nor manifest.

Comma/A2D2 default manifest is `OUTPUT_ROOT/manifest.jsonl`; `--manifest` changes it, but it must remain outside source root. Cityscapes/Waymo write no manifest unless `--manifest /outside/source/provenance.jsonl` is supplied. JSONL records source dataset/root, selected scope, pair key, source RGB/mask, destination, mapping version, status (`converted`, `reused`, `validated`, or `skipped`), and ignored/transparent/unknown color diagnostics. Unknown colors and alpha below 255 map exactly to `255`; no nearest-color matching or train-ID conversion occurs.

### KITTI-360 Policy

KITTI-360 needs `data_2d_raw` RGB data as well as semantic annotations. Download and mount roughly 128 GB of RGB data before conversion or loader use; semantic-only installs report missing RGB instead of inventing pairs. Official train/val frame-list files are authoritative. Discovery never scans semantic PNGs outside selected list entries.

`convert_kitti360.py` requires external `--output-root`, preserves selected semantic-mask paths relative to source root, preflights every pair and dimension, validates existing outputs, writes atomically, and defaults to JSONL provenance. `--partitions train val`, `--cameras 00`, and optional `--drives ...` limit official-list entries. Camera 01 uses separate extracted annotations by default; `--image-01-annotations` overrides its `train` annotation root. `--skip-unpaired`, `--dry-run`, and `--manifest` match comma/A2D2 behavior.

Native source IDs are validated before integer casting. Unknown source IDs fail. Output IDs are exactly `0..34` and `255`.

| KITTI-360 source IDs | Target raw ID | Policy |
| --- | ---: | --- |
| `0..33` | unchanged | Shared raw Cityscapes IDs. |
| `34` | `11` | building |
| `35` | `13` | fence |
| `36` | `16` | tunnel |
| `37` | `17` | pole |
| `38..44` | `255` | unsupported/ignored categories |
| `255` | `255` | ignore |

## Loader Contract

`sim_to_real.IntegratedSegmentationDataset` is canonical standalone loader package for this contract; it remains independent from RCILv3D driving policy. Consult `sim_to_real/docs/integrated-segmentation-dataset.md` for source configuration, cache, sample fields, and temporal manifests.

For each selected dataset/split/subset it independently indexes RGB and masks, asserts matching key sets, rejects duplicates, and retains explicit exclusions only with `skip_unpaired=True`. Persisted index metadata records source counts, keys, and exclusions so partial mode is explicit. It preserves source transformations documented here: A2D2 palette conversion, comma heuristics, alpha-to-255 behavior, unknown-color ignore handling, raw Cityscapes/Waymo identity labels, and validated KITTI-360 ID conversion. Raw labels remain `0..34` or `255`; `valid_mask` excludes only `255`, not a semantic subset.

Temporal mode is strict, not inferred from arbitrary sorted files. Native A2D2 clips group scene/camera and require exact ordinal continuity plus monotonic bounded `cam_tstamp` sidecars. Other sources need explicit temporal manifest sequence/camera/frame/timestamp fields. Comma stills, sparse Cityscapes, Waymo paths without segment IDs, and native KITTI-360 selections remain single-frame by default.
