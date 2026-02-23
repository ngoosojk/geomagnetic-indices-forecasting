# Geomagnetic Indices Forecasting Using Multitask LSTM Framework

This repository contains a geomagnetic storm forecasting architecture that uses **solar wind data from NASA OMNIweb** and **geomagnetic indices from the GFZ Helmholtz Centre for Geosciences**.  

 A multitask **Long Short‑Term Memory (LSTM)** architecture is developed that forecasts:

- **Hp60 index** 
- **Dst index**

Forecasts are produced for three lead times: **t+1, t+2, and t+3 hours**.

---

## Index Descriptions

### Hp60 Index
- Planetary‑scale geomagnetic activity index (60‑minute resolution).  
- Part of the Hpo index family that was developed to address limitations of the traditional Kp index.  
- **Open‑ended** in nature.  
- Derived from **1‑minute data** from 13 subauroral observatories worldwide.  
- Values increase in **steps of one third** (… 8⅔, 9, 9⅓, 9⅔, 10 …).  

### Dst Index
- Measures average change in the horizontal component of Earth’s magnetic field at low‑latitude stations.  
- Proxy for **magnetospheric ring current strength**.  
- More negative Dst values indicates **stronger geomagnetic storms**.  

---

## Data Sources

- **NASA OMNI2** hourly solar wind and IMF data  
- **GFZ Hp60 and ap60** geomagnetic indices  

Pipeline uses below parameters as predictors:

- `Dst_Index`, `Hp60`, `ap60`, `Kp_Index`, `ap_Index`  
- `Proton_Density`, `Bulk_Speed`, `Field_Magnitude_Avg`  
- `Bz_GSM`, `By_GSM`, `Delta_Dst` and `clock_angle`  

---

## Model Overview

Horizon‑specific dual‑encoder multitask LSTM:

- Three separate models: **t+1, t+2, t+3 hours**.  

**Hp60 branch**
- Input: 168‑hour sequences  
- Output: Hp60 class (fixed bins at one‑third steps)  

**Dst branch**
- Input: 6‑hour sequences + `Delta_Dst`  
- Output: scaled Dst value  

**Joint head**
- Dst predicted from Dst encoder  
- Hp60 predicted from Hp encoder conditioned on Dst output  

**Training design**
- Hp60: focal loss + ordinal penalty + class weights  
- Dst: custom storm‑weighted MSE
- Oversampling of moderate/strong storm sequences  
- Context: 168 h (Hp60), 6 h + ΔDst (Dst)            |

---
## Performance Results

- The models achieve low root mean square errors (RMSEs) of **0.67, 0.93, and 1.11** for Hp60 at 1‑, 2‑, and 3‑hour lead times, respectively.  
- For the Dst index, RMSEs range between **3.81 and 8.83 nT**, while corresponding correlation coefficients values range between **0.96 and 0.81** across the three lead times.

---

## Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/ngoosojk/geomagnetic-indices-forecasting.git
```

### 2. Run on Kaggle  

- Upload the training notebook to Kaggle.

- Enable GPU accelerator in notebook settings.

- Run all cells in the notebook. Models and preprocessing artifacts will be saved under space_weather_model_dual_horizons/.


