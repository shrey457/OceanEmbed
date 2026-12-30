# OceanEmbed

Satellites only see the surface of the ocean, so I built OceanEmbed to reconstruct 3D subsurface water temperatures down to 1000 m across the North Indian Ocean using daily surface satellite data (Smart India Hackathon, Problem Statement 26066). I trained a PyTorch U-Net against GLORYS12V1 ocean reanalysis data and put together a small web dashboard so I could poke around the predictions, check errors, and view vertical depth profiles in the browser.

[![OceanEmbed Dashboard](docs/dashboard.jpg)](https://youtu.be/uDeV9b4mux8)

[Watch the demo video on YouTube](https://youtu.be/uDeV9b4mux8)

## What I Built

I set up the pipeline to take 7 daily surface physical variables, add spatial coordinates (CoordConv) and cyclic day-of-year encodings, and predict temperature across 15 depth levels from 0 m to 1000 m on a 0.25-degree grid. Everything is trained on daily data from 2023 (365 days) with a chronological 80/20 split instead of a random one.

I went with a chronological split on purpose: daily ocean states change slowly, so if you randomly split days into train and test sets, the model basically peeks at neighboring days and gives overly flattering scores. Keeping the final 73 days completely unseen gives a much more honest check.

### Domain & Data

| Parameter | Value |
|---|---|
| Region | North Indian Ocean (5.0 N - 30.0 N, 45.0 E - 105.0 E) |
| Spatial Grid | 0.25 deg x 0.25 deg (101 latitudes x 241 longitudes) |
| Time Range | Daily (2023-01-01 to 2023-12-31, 365 days) |
| Train / Test Split | Chronological 80% / 20% (first 292 days train, final 73 days unseen test) |
| Input Channels (11) | `sst`, `sss`, `ssh`, `u_curr`, `v_curr`, `u_wind`, `v_wind`, normalized `lat`, `lon`, `sin(day)`, `cos(day)` |
| Output Depths (15) | `0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000` m |

### Datasets I Used

* **Target temperature:** Copernicus Marine GLORYS12V1 Global Ocean Physics Reanalysis (`cmems_mod_glo_phy_my_0.083deg_P1D-m`, variable `thetao`)
* **Sea surface temperature (SST):** OSTIA L4 Reprocessed (`METOFFICE-GLO-SST-L4-REP-OBS-SST`)
* **Sea surface salinity (SSS):** Copernicus Multi-Observation Global SSS (`cmems_obs-mob_glo_phy-sss_my_multi_P1D-m`)
* **Sea surface height (SSH):** DUACS L4 Multi-Satellite Altimetry (`cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D`)
* **Surface currents:** NASA PO.DAAC OSCAR L4 (`OSCAR_L4_OC_FINAL_V2.0`)
* **Surface winds:** NASA PO.DAAC CCMP v3.1 (`CCMP_WINDS_10M6HR_L4_V3.1`)

## Model & Training

The model, `OceanEmbedCNN` (`src/models/ocean_embed_cnn.py`), is a 4-level U-Net CNN (`base_features=32`).

* **Input:** `(Batch, 11, 101, 241)`
* **Encoder:** `DoubleConv` (32) -> `Down` (64) -> `Down` (128) -> `Down` bottleneck (256), using 3x3 convolutions, BatchNorm, ReLU, and 2x2 MaxPool
* **Decoder:** Three `Up` blocks using bilinear upsampling, dynamic padding, and skip-connection concatenation, followed by a 1x1 `OutConv`
* **Output:** `(Batch, 15, 101, 241)` normalized temperature predictions

A few practical decisions I made here:

* I added normalized `lat` and `lon` channels (CoordConv) so the network knows where on the map it's looking, plus `sin(day)` and `cos(day)` so it can pick up seasonal patterns smoothly across the year.
* I used bilinear upsampling with dynamic padding in the decoder so the skip connections line up cleanly on the odd `101 x 241` grid without shape mismatches.
* I wrote the training loop (`src/training/train.py`) with AdamW, MSE loss, and PyTorch AMP so it trains faster and uses less GPU memory, which helps a lot on Colab's T4.
* I also included a synthetic data generator (`src/data/download.py`) so you can sanity-check the whole pipeline without waiting to download real satellite files first.

## Repo Structure

```text
OceanEmbed/
├── config.yaml                  # Region bounds, depth levels, model and training config
├── requirements.txt             # Python dependencies
├── env.txt                      # Environment variable template for data APIs
├── DATA_HANDOFF.md              # Tensor and preprocessing specification
├── docs/
│   └── dashboard.jpg            # Dashboard screenshot
├── notebooks/
│   └── demo_inference.py        # Generates a static comparison plot (results/ocean_embed_inference.png)
└── src/
    ├── data/
    │   ├── download.py          # Synthetic data generator for quick pipeline checks
    │   ├── download_real.py     # Copernicus Marine and NASA Earthdata downloader
    │   ├── preprocess.py        # Regridding, Z-score normalization, and daily alignment
    │   └── dataset.py           # PyTorch Dataset with CoordConv and seasonal features
    ├── models/
    │   └── ocean_embed_cnn.py   # 4-level U-Net CNN (base_features=32, bilinear upsampling)
    ├── training/
    │   └── train.py             # AdamW + MSE training loop with PyTorch AMP
    ├── evaluation/
    │   └── metrics.py           # RMSE, Mean Bias, and Pearson correlation
    └── app/
        ├── main.py              # FastAPI server for inference and static assets
        └── static/              # Web dashboard (index.html, style.css, app.js)
```

## Run It Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add Your API Credentials

Make free accounts on [Copernicus Marine Service](https://marine.copernicus.eu/) and [NASA Earthdata](https://urs.earthdata.nasa.gov/), then create a `.env` file in the project root (following `env.txt`):

```env
COPERNICUS_MARINE_SERVICE_USERNAME='your_username'
COPERNICUS_MARINE_SERVICE_PASSWORD='your_password'
EARTHDATA_USERNAME='your_username'
EARTHDATA_PASSWORD='your_password'
```

Wrap your passwords in single quotes if they contain special characters like `#` so dotenv parses them properly.

### 3. Download, Preprocess, and Train

```bash
python src/data/download_real.py
python src/data/preprocess.py
python src/training/train.py
```

This saves the trained weights to `models/best_ocean_embed_cnn.pth` and the preprocessed NetCDF tensors to `data/processed/`.

If you just want a quick static comparison plot (`results/ocean_embed_inference.png`) instead of opening the web app:

```bash
python notebooks/demo_inference.py
```

### 4. Start the Dashboard

Run this from the repo root:

```bash
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

## Run It on Google Colab

If you don't have a CUDA GPU locally, you can run everything on a free Google Colab T4 GPU. That's how I set it up to stay easy to reproduce.

### 1. Switch to a T4 GPU and Clone

Go to **Runtime -> Change runtime type -> T4 GPU**, then run:

```python
!git clone [https://github.com/shrey457/OceanEmbed.git](https://github.com/shrey457/OceanEmbed.git)
%cd OceanEmbed
!pip install -q xarray dask netCDF4 h5netcdf copernicusmarine earthaccess python-dotenv fastapi uvicorn pyngrok
```

### 2. Write `.env` Without Hardcoding Passwords

```python
from getpass import getpass

cm_user = input("Copernicus Username: ")
cm_pass = getpass("Copernicus Password: ")
ed_user = input("NASA Earthdata Username: ")
ed_pass = getpass("NASA Earthdata Password: ")

with open(".env", "w") as f:
    f.write(f"COPERNICUS_MARINE_SERVICE_USERNAME='{cm_user}'\n")
    f.write(f"COPERNICUS_MARINE_SERVICE_PASSWORD='{cm_pass}'\n")
    f.write(f"EARTHDATA_USERNAME='{ed_user}'\n")
    f.write(f"EARTHDATA_PASSWORD='{ed_pass}'\n")
```

### 3. Download, Preprocess, and Train

```python
!python src/data/download_real.py
!python src/data/preprocess.py
!python src/training/train.py
```

### 4. Expose the Dashboard via ngrok

This starts FastAPI in the background and tunnels port `8000` using `pyngrok` (grab a free token from [dashboard.ngrok.com](https://dashboard.ngrok.com)):

```python
import subprocess, time, urllib.request
from getpass import getpass
from pyngrok import ngrok

log_f = open("uvicorn.log", "w")
subprocess.Popen(
    ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"],
    stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
)
time.sleep(10)
print("Backend status:", urllib.request.urlopen("[http://127.0.0.1:8000/api/config](http://127.0.0.1:8000/api/config)").status)

ngrok.set_auth_token(getpass("Paste ngrok authtoken: "))
print("Dashboard URL:", ngrok.connect(8000).public_url)
```

## What the Dashboard Does

I kept the frontend plain (vanilla HTML/CSS/JS + Plotly.js) instead of bringing in a heavy framework. It lets you:

* **Jump to any day:** Pick a date (`DD/MM/YYYY`) or drag the day slider across all 365 days, with an automatic `TRAIN SPLIT` or `UNSEEN TEST` label.
* **Change depths:** Slide through or select any of the 15 depth levels (`0 m` to `1000 m`), with color scaling updated per slice.
* **Check the numbers live:** View Slice Accuracy, 3D Day Accuracy, RMSE, MAE, Mean Bias, Pearson correlation, and mean ocean temperatures for the selected slice.
* **Click any ocean point:** Click on a map to plot the `0 - 1000 m` vertical temperature profile comparing GLORYS ground truth against OceanEmbed predictions.
* **Export data:** Download the active day and depth slice (`lat`, `lon`, `true_c`, `pred_c`, `error_c`) as a CSV.

## Tech Stack

* **ML & Data:** PyTorch, xarray, Dask, netCDF4, NumPy, PyYAML
* **Data Download:** copernicusmarine, earthaccess, python-dotenv
* **Backend:** FastAPI, Uvicorn
* **Frontend:** Vanilla HTML/CSS/JavaScript, Plotly.js

## Author

Built by [Shreyash Chaturvedi (@shrey457)](https://github.com/shrey457).# OceanEmbed

Deep learning framework for 3D subsurface ocean temperature reconstruction in the North Indian Ocean using daily surface satellite observations.

[![OceanEmbed Dashboard](docs/dashboard.jpg)](https://youtu.be/uDeV9b4mux8)

[Watch Demo Video on YouTube](https://youtu.be/uDeV9b4mux8)

## Overview

OceanEmbed predicts temperature across 15 depth levels (0 m to 1000 m) on a 0.25-degree spatial grid from 7 daily surface physical variables, augmented with spatial coordinates (CoordConv) and cyclic day-of-year encodings. The model is trained against GLORYS12V1 ocean reanalysis with a chronological 80/20 train/test split across 2023 (365 days).

### Domain & Data Specification

| Parameter | Value |
|---|---|
| Region | North Indian Ocean (5.0 N - 30.0 N, 45.0 E - 105.0 E) |
| Spatial Grid | 0.25 deg x 0.25 deg (101 latitudes x 241 longitudes) |
| Temporal Resolution | Daily (2023-01-01 to 2023-12-31, 365 days) |
| Train / Test Split | Chronological 80% / 20% (first 292 days train, final 73 days unseen test) |
| Input Channels (11) | `sst`, `sss`, `ssh`, `u_curr`, `v_curr`, `u_wind`, `v_wind`, normalized `lat`, `lon`, `sin(day)`, `cos(day)` |
| Output Depths (15) | `0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000` m |

### Data Sources

* **Target Temperature:** Copernicus Marine GLORYS12V1 Global Ocean Physics Reanalysis (`cmems_mod_glo_phy_my_0.083deg_P1D-m`, variable `thetao`)
* **SST:** OSTIA L4 Reprocessed (`METOFFICE-GLO-SST-L4-REP-OBS-SST`)
* **SSS:** Copernicus Multi-Observation Global SSS (`cmems_obs-mob_glo_phy-sss_my_multi_P1D-m`)
* **SSH:** DUACS L4 Multi-Satellite Altimetry (`cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D`)
* **Surface Currents:** NASA PO.DAAC OSCAR L4 (`OSCAR_L4_OC_FINAL_V2.0`)
* **Surface Winds:** NASA PO.DAAC CCMP v3.1 (`CCMP_WINDS_10M6HR_L4_V3.1`)

## Repository Structure

```text
OceanEmbed/
├── config.yaml                  # Region bounds, depth levels, model and training config
├── requirements.txt             # Python dependencies
├── env.txt                      # Environment variable template for data APIs
├── DATA_HANDOFF.md              # Tensor and preprocessing specification
├── docs/
│   └── dashboard.jpg            # Interactive dashboard screenshot
├── notebooks/
│   └── demo_inference.py        # Generates static comparison plot (results/ocean_embed_inference.png)
└── src/
    ├── data/
    │   ├── download.py          # Synthetic data generator for quick pipeline checks
    │   ├── download_real.py     # Copernicus Marine and NASA Earthdata downloader
    │   ├── preprocess.py        # Regridding, Z-score normalization, and daily alignment
    │   └── dataset.py           # PyTorch Dataset with CoordConv and seasonal features
    ├── models/
    │   └── ocean_embed_cnn.py   # 4-level U-Net CNN (base_features=32, bilinear upsampling)
    ├── training/
    │   └── train.py             # AdamW + MSE training loop with PyTorch AMP
    ├── evaluation/
    │   └── metrics.py           # RMSE, Mean Bias, and Pearson correlation
    └── app/
        ├── main.py              # FastAPI server for model inference and static assets
        └── static/              # Web dashboard (index.html, style.css, app.js)
```

## Model Architecture

`OceanEmbedCNN` (`src/models/ocean_embed_cnn.py`) is a U-Net convolutional network:

* **Input:** `(Batch, 11, 101, 241)`
* **Encoder:** `DoubleConv` (32) -> `Down` (64) -> `Down` (128) -> `Down` bottleneck (256) using 3x3 convolutions, BatchNorm, ReLU, and 2x2 MaxPool
* **Decoder:** Three `Up` blocks (bilinear upsampling with dynamic padding and skip-connection concatenation) -> 1x1 `OutConv`
* **Output:** `(Batch, 15, 101, 241)` normalized temperature predictions

## Running Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Credentials

Register for free accounts at [Copernicus Marine Service](https://marine.copernicus.eu/) and [NASA Earthdata](https://urs.earthdata.nasa.gov/), then create a `.env` file in the project root (see `env.txt`):

```env
COPERNICUS_MARINE_SERVICE_USERNAME='your_username'
COPERNICUS_MARINE_SERVICE_PASSWORD='your_password'
EARTHDATA_USERNAME='your_username'
EARTHDATA_PASSWORD='your_password'
```

Wrap passwords in single quotes if they contain special characters such as `#`.

### 3. Download, Preprocess, and Train

```bash
python src/data/download_real.py
python src/data/preprocess.py
python src/training/train.py
```

Trained weights are saved to `models/best_ocean_embed_cnn.pth`, and preprocessed NetCDF tensors are saved to `data/processed/`.

To generate a standalone static evaluation figure (`results/ocean_embed_inference.png`):

```bash
python notebooks/demo_inference.py
```

### 4. Launch the Dashboard

Run from the repository root:

```bash
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Running on Google Colab

If you do not have a local CUDA GPU, you can run the full pipeline on a free Google Colab T4 GPU runtime.

### 1. Set Runtime & Clone

In Google Colab, select **Runtime -> Change runtime type -> T4 GPU**, then run:

```python
!git clone https://github.com/shrey457/OceanEmbed.git
%cd OceanEmbed
!pip install -q xarray dask netCDF4 h5netcdf copernicusmarine earthaccess python-dotenv fastapi uvicorn pyngrok
```

### 2. Configure `.env` Securely

```python
from getpass import getpass

cm_user = input("Copernicus Username: ")
cm_pass = getpass("Copernicus Password: ")
ed_user = input("NASA Earthdata Username: ")
ed_pass = getpass("NASA Earthdata Password: ")

with open(".env", "w") as f:
    f.write(f"COPERNICUS_MARINE_SERVICE_USERNAME='{cm_user}'\n")
    f.write(f"COPERNICUS_MARINE_SERVICE_PASSWORD='{cm_pass}'\n")
    f.write(f"EARTHDATA_USERNAME='{ed_user}'\n")
    f.write(f"EARTHDATA_PASSWORD='{ed_pass}'\n")
```

### 3. Download, Preprocess, and Train

```python
!python src/data/download_real.py
!python src/data/preprocess.py
!python src/training/train.py
```

### 4. Serve the Dashboard from Colab

Start FastAPI in a detached background process and expose port `8000` using a tunnel such as `pyngrok` (requires a free token from [dashboard.ngrok.com](https://dashboard.ngrok.com)):

```python
import subprocess, time, urllib.request
from getpass import getpass
from pyngrok import ngrok

log_f = open("uvicorn.log", "w")
subprocess.Popen(
    ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"],
    stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
)
time.sleep(10)
print("Backend status:", urllib.request.urlopen("http://127.0.0.1:8000/api/config").status)

ngrok.set_auth_token(getpass("Paste ngrok authtoken: "))
print("Dashboard URL:", ngrok.connect(8000).public_url)
```

## Dashboard Capabilities

* **Temporal Navigation:** Calendar date picker (`DD/MM/YYYY`) and day slider across all 365 days, with automatic `TRAIN SPLIT` / `UNSEEN TEST` indicator.
* **Depth Selection:** Interactive slider and 15-level selector (`0 m` to `1000 m`) with per-slice dynamic color scaling.
* **Validation Metrics:** Real-time calculation of Slice Accuracy, 3D Day Accuracy, RMSE, MAE, Mean Bias, Pearson correlation, and mean temperatures over ocean pixels.
* **Coordinate Probing:** Click any ocean location on the maps to plot the `0 - 1000 m` vertical temperature profile comparing GLORYS ground truth against OceanEmbed predictions.
* **Data Export:** Download the active day and depth slice (`lat`, `lon`, `true_c`, `pred_c`, `error_c`) as a CSV file.

## Tech Stack

* **ML & Data Processing:** PyTorch, xarray, Dask, netCDF4, NumPy, PyYAML
* **Data Retrieval:** copernicusmarine, earthaccess, python-dotenv
* **Backend:** FastAPI, Uvicorn
* **Frontend:** Vanilla HTML/CSS/JavaScript, Plotly.js
