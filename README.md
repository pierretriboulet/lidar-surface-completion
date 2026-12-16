# LiDAR surface completion

How accurately can a convolutional network reconstruct a LiDAR surface when 60% of the measured cells are hidden? This experiment uses 110,000 real laser returns from the Autzen Stadium area in Eugene, Oregon. It compares an eight-neighbour inverse-distance interpolator (IDW) with a PyTorch residual CNN that learns a correction to that interpolator.

![Measured elevations, sparse input, interpolation and CNN reconstruction for the eastern test strip](results/reconstruction.png)

> The figure and numbers currently stored in results/ are the historical NumPy prototype run. They are retained as a reference, not presented as results from the new PyTorch implementation. Run the experiment again to generate PyTorch metrics, a new figure and a checkpoint.

## Historical NumPy prototype results

| Method | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Inverse-distance interpolation | 0.976 m | 1.875 m |
| NumPy residual model | **0.913 m** | **1.814 m** |

These results correspond to the earlier implementation and must not be used to claim a PyTorch improvement. The new implementation writes fresh results to results/metrics.json.

## Run locally

Use Python 3.12 and create an isolated environment:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python experiment.py --device auto
python -m unittest discover -s tests -v
~~~

The first run downloads a 3.7 MB LAS file and verifies its SHA-256. Later runs use the cached file in data/. For a fully offline run, place the pinned LAS file (https://github.com/PDAL/PDAL/raw/refs/tags/2.8.4/test/data/las/autzen_trim.las) at data/autzen_trim.las before training.

### Compute device

The --device auto option selects the first available device in this order:

1. NVIDIA GPU through CUDA.
2. Apple Silicon GPU through PyTorch MPS.
3. CPU fallback.

On a supported Apple Silicon Mac, install the requirements normally and run:

~~~bash
python experiment.py --device mps
~~~

On a machine with a supported NVIDIA GPU and CUDA-enabled PyTorch:

~~~bash
python experiment.py --device cuda
~~~

For CUDA installations, use the matching command from the official PyTorch installation selector (https://pytorch.org/get-started/locally/). You can force CPU execution with --device cpu.

A short smoke test can use python experiment.py --epochs 2 --output /tmp/lidar-demo. The default run uses seed 17, 24 epochs and a batch size of 128.

## Experiment design

1. **Make the target.** Rasterize the highest LiDAR return in each 2 m × 2 m cell. This yields a digital surface model that includes structures and vegetation. Cells without an original measurement have no reference height and are excluded from scoring.
2. **Hold out a region.** Split the raster west to east by width. The western 60% is used for training, the middle 20% for checkpoint selection and the eastern 20% for testing. All masks, neighbourhoods and interpolations are constructed inside their own strip.
3. **Build the sparse input.** Randomly retain 40% of measured cells. IDW estimates the hidden heights using the eight nearest visible cells with weights proportional to inverse squared distance.
4. **Learn a residual.** The network receives a 5 × 5 patch with two channels: interpolated heights relative to the centre and a binary observation mask. Two valid 3 × 3 Conv2d layers extract spatial features; a small MLP predicts a correction in metres. Its final layer is zero-initialised, so the model initially reproduces IDW exactly.
5. **Train and select.** PyTorch DataLoader batches train the model with Huber loss and AdamW. A fresh training mask is sampled each epoch. The checkpoint with the lowest validation mean absolute error is retained.
6. **Evaluate.** The selected checkpoint is evaluated on three fixed test masks. Both methods have access to the same observations. MAE and RMSE are computed only at hidden cells with known reference elevations.

The model and training loop run on the machine that launches experiment.py. They do not use GitHub as a compute service. The checkpoint is written to results/model.pt (and ignored by Git); metrics and the reconstruction plot are written to results/.

## Data and related work

Watershed Sciences provided the Autzen survey for the libLAS project in 2010. The experiment downloads the autzen_trim.las excerpt distributed with PDAL 2.8.4, and converts its coordinates from feet to metres. Dataset provenance: https://github.com/PDAL/data/tree/main/autzen. Test fixture: https://github.com/PDAL/PDAL/blob/2.8.4/test/data/las/autzen_trim.las.

For comparison with the mobile LiDAR work at Mines Paris, the Paris-rue-Madame paper describes a street-level survey with point-wise semantic and object annotations. Its acquisition geometry and labels make it a separate benchmark. Serna et al., ICPRAM 2014: https://hal.science/hal-00963812/.
