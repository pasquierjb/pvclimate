# PV Climate Pipeline

This repository provides a **pipeline to prepare climate data for PV analysis**.  
It downloads and processes historical and projected climate datasets, corrects biases, and downscales projections to **hourly resolution**. These outputs can then be used as input for PV yield computation or other renewable energy analyses.

---

## Pipeline Overview

The pipeline includes:

1. **ERA5 hourly data retrieval**  
2. **CMIP6 daily climate projections retrieval**  
3. **Bias correction (quantile mapping)**  
4. **PVGIS hourly data retrieval**  
5. **Downscaling CMIP6 projections to hourly values**  
6. **Saving final hourly climate datasets**  


---

## Usage

1. Clone the repository:

```bash
git clone https://github.com/pasquierjb/pvclimate.git
cd pvclimate
```

2. Create a `.env` file in the project root with your CDS API key (to get ERA5 data from ERA5 hourly time-series on the CDS):

```bash
CDS_API_KEY=your_cds_api_key
```

Register and follow instructions on **EarthDataHub**: https://earthdatahub.destine.eu/getting-started to store your token in the .netrc file.

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Change parameters in `full_pipeline.py` as needed:

```python

# ------------------------------
# 1️⃣ PARAMETERS
# ------------------------------
latitude=43.53
longitude=5.43
model="MPI-ESM1-2-HR"
scenario="ssp245"
```

5. Run the full pipeline:

```bash
python pipelines/full_pipeline.py
```

All outputs are saved in the `Data/` folder.