# canopy-shift

**Tree-canopy segmentation in very-high-resolution aerial images, and what happens when the date or the sensor changes.**

A canopy map trained on one orthophoto campaign is usually applied to the next one: another year, another season, another camera, another sun angle. This project measures how badly a deep segmentation model breaks under that shift, and compares the cheap ways to repair it.

Everything runs on procedurally generated VHR tiles with pixel-exact canopy masks (`canopy/synth.py`): soil, roads, roofs, **lawns (green but not canopy)** and tree crowns with cast shadows. Each acquisition (`Domain`) changes radiometric gain and offset, leaf colour (phenology), sun azimuth (shadow direction), ground sampling distance (blur) and sensor noise. The same layout can be rendered under any acquisition, so the only thing that changes between domains is the image, not the ground truth.

## Method
- **Model:** small U-Net in PyTorch (BatchNorm, Dice + BCE loss), trained on 400 tiles from `2020_summer_A`.
- **Targets:** `2023_spring_B` (other sensor and colour balance, sun from the other side, coarser resolution) and `2017_autumn_C` (leaves turning yellow-brown, darker scene).
- **Repairs compared:**
  - *histogram matching* of target tiles to the source (no training, no labels)
  - *AdaBN*: re-estimate BatchNorm statistics on 100 unlabelled target tiles
  - *photometric augmentation* during training (gain, offset, blur, noise)
  - *augmentation + AdaBN*
  - *fine-tuning on 5 labelled target tiles*
- **Metrics:** canopy IoU and pixel calibration error (ECE), 3 seeds, 100 test tiles per domain.

## Results

| method | 2020 summer (same date) | 2023 spring (new sensor) | 2017 autumn (new season) |
|---|---|---|---|
| source only | **0.994** | 0.001 | 0.003 |
| histogram matching | – | 0.698 | 0.035 |
| AdaBN (no labels) | – | 0.823 | 0.120 |
| augmentation | 0.951 | 0.254 | 0.133 |
| augmentation + AdaBN | – | 0.753 | 0.464 |
| **fine-tune, 5 labelled tiles** | – | **0.890** | **0.910** |

![IoU by method](results/iou.png)
![examples](results/examples.png)

**What it shows**
1. A model that is near-perfect on its own campaign (IoU 0.99) can find **no trees at all** on the next one. Accuracy on the training date does not predict accuracy on a new one.
2. When the shift is radiometric (sensor, colour balance, resolution), **label-free fixes recover most of it**: AdaBN alone reaches 0.82.
3. When the shift is **phenological** (leaf colour changes), radiometric fixes fail (≤ 0.46): the model learned "green texture = tree", and lawns stay green while trees do not. **Five labelled tiles from the new date bring IoU to 0.91.**
4. Practical rule for an operational canopy map: check every new campaign with a handful of hand-labelled tiles before trusting it, and budget a few labels per new season or sensor.

## Limitations / next steps
- Synthetic tiles: real orthophotos add occlusion, tall-building shadows, mixed species and JPEG artefacts. The next step is the same protocol on real multi-date orthophotos (e.g. IGN BD ORTHO / open city orthophotos) with QGIS/GDAL/Rasterio I/O.
- Add a near-infrared band (NDVI makes phenology shifts much easier), larger backbones (SegFormer), and uncertainty-based selection of which tiles to label.

## Reproducing the results

```bash
pip install -e . pytest
pytest -q
python run_all.py
```

`run_all.py` takes about 8 minutes on a CPU and writes the tables and figures to `results/`.
