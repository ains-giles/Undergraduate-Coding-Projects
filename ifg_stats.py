import os

#os.environ["PROJ_LIB"] = "/Users/ainsleyg/anaconda3/share/proj"

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
from pathlib import Path
from datetime import datetime


base = Path("/Volumes/Untitled/GEOL399/interferograms/palisades data/apr21-dec21")
out_csv = base / 'palisades_ifg_apr21_dec21_fire.csv' #'palisades_ifg_apr21_dec21_control_stats.csv'

#for 2021 palisades fire
start_date = datetime(2021, 4, 1)

rows = []

for d in sorted(base.iterdir()):
    if not d.is_dir():
        continue

    parts = d.name.split("_") #splitting naming convention by separators
    
    #pulling out ref and target date from name and converting to datetime
    ref = parts[3]        # YYYYMMDD
    target = parts[4]        # YYYYMMDD
    ref_dt = datetime.strptime(ref, "%Y%m%d")
    target_dt = datetime.strptime(target, "%Y%m%d")
    
    if target_dt < start_date:
        continue

    #month_name = target_dt.strftime("%b %Y")
    month_name = target_dt.strftime("%Y-%m-%d")
    dt_days = (target_dt - ref_dt).days

    corr = next(d.glob("*_corr.tif"), None)
    wrap = next(d.glob("*_wrapped_phase.tif"), None)

    row = {"folder": d.name, "ref_date": ref, "target_date": target, "delta_t_days": dt_days, "month": month_name}

    for label, fp in [("corr", corr), ("wrapped", wrap)]:
        if fp is None:
            row[f"{label}_mean"] = np.nan
            row[f"{label}_median"] = np.nan
            row[f"{label}_std"] = np.nan
            row[f"{label}_npix"] = 0
            continue

        with rasterio.open(fp) as src: #opens raster file 
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True) #transforms coords from lat/lon to raster coord system
            #pulled coords from asf database
            xmin, ymin = transformer.transform(-118.5692, 34.095) #converts lower left corner of rectangle control:-118.7905, 34.0696, new control: -118.5679, 34.1135, palisades: -118.5692, 34.095
            xmax, ymax = transformer.transform(-118.559, 34.1026)#converts upper right corner of rectangle, control: -118.6897, 34.1148, new control: -118.5556, 34.1241, palisades: -118.559, 34.1026
            box = from_bounds(xmin, ymin, xmax, ymax, src.transform) #creates a box for pixels in rect
            a = src.read(1, window=box).astype("float64") #read just pixels inside box
            
            if src.nodata is not None: #replace nodata values w nan
                a[a == src.nodata] = np.nan
                
            a[~np.isfinite(a)] = np.nan #replace invalid vals w nan

        x = a[np.isfinite(a)]
        row[f"{label}_npix"] = int(x.size)
        row[f"{label}_mean"] = float(np.mean(x)) if x.size else np.nan
        row[f"{label}_median"] = float(np.median(x)) if x.size else np.nan
        row[f"{label}_std"] = float(np.std(x, ddof=0)) if x.size else np.nan

    rows.append(row)

pd.DataFrame(rows).to_csv(out_csv, index=False)
print("wrote:", out_csv)
