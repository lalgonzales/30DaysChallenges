"""Build feels-like.csv: afternoon air and apparent temperature over Honduras.

Hourly ERA5 temperature, relative humidity and wind (Open-Meteo's historical
API, model `era5_seamless`: temperature and humidity from ERA5-Land at 0.1°,
wind from ERA5) for April and May, the hottest months, of YEARS. Points sit on
a STEP° grid inside Honduras. For each point the afternoon hours (12:00-16:00
local time) are averaged: the air temperature and Steadman's apparent
temperature in the shade, the version the Australian Bureau of Meteorology
uses:

    AT = T + 0.33 e - 0.70 ws - 4.00

with T the air temperature (°C), e the water vapour pressure (hPa) and ws the
wind speed at 10 m (m/s). Responses are cached in CACHE so a rerun downloads
nothing.

Usage:
    uv run maps/2026/day28/feels_like.py CACHE_DIR
"""

import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

YEARS = range(2023, 2026)  # three seasons keep the run under the API's hourly limit
STEP = 0.1  # degrees, ERA5-Land's grid
BATCH = 50  # points per request
API = "https://archive-api.open-meteo.com/v1/archive"
WFS = "https://geoserver.icf.gob.hn/icfpub/wfs"
OUT = Path(__file__).with_name("feels-like.csv")


def apparent_temperature(t: pd.Series, rh: pd.Series, ws: pd.Series) -> pd.Series:
    """Steadman's apparent temperature in the shade (BoM), all in °C."""
    e = rh / 100 * 6.105 * np.exp(17.27 * t / (237.7 + t))  # vapour pressure, hPa
    return t + 0.33 * e - 0.70 * ws - 4.00


def grid_inside_honduras() -> gpd.GeoDataFrame:
    municipalities = gpd.read_file(
        f"{WFS}?service=WFS&version=2.0.0&request=GetFeature"
        "&typeNames=limite_municipales_gp&outputFormat=application/json"
    )
    honduras = municipalities.to_crs(4326).union_all()
    west, south, east, north = honduras.bounds
    lons = np.arange(np.floor(west / STEP) * STEP, east + STEP, STEP).round(2)
    lats = np.arange(np.floor(south / STEP) * STEP, north + STEP, STEP).round(2)
    lon, lat = (a.ravel() for a in np.meshgrid(lons, lats))
    points = gpd.GeoDataFrame(
        {"lon": lon, "lat": lat}, geometry=gpd.points_from_xy(lon, lat), crs=4326
    )
    return points[points.within(honduras)].reset_index(drop=True)


def fetch(points: pd.DataFrame, year: int, path: Path) -> list[dict]:
    if not path.exists():
        params = {
            "latitude": ",".join(map(str, points.lat)),
            "longitude": ",".join(map(str, points.lon)),
            "start_date": f"{year}-04-01",
            "end_date": f"{year}-05-31",
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            "wind_speed_unit": "ms",
            "timezone": "America/Tegucigalpa",
            "models": "era5_seamless",
        }
        for _ in range(12):
            response = requests.get(API, params=params, timeout=120)
            if response.status_code != 429:  # too many requests: wait and retry
                break
            print("rate limited, waiting", response.text[:120])
            time.sleep(300)
        response.raise_for_status()
        path.write_text(response.text)
        time.sleep(2)
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else [data]


def main(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    points = grid_inside_honduras()
    print(len(points), "grid points inside Honduras")
    rows = []
    for start in range(0, len(points), BATCH):
        batch = points.iloc[start : start + BATCH]
        hours = {i: [] for i in batch.index}
        elevation = {}
        for year in YEARS:
            for i, place in zip(
                batch.index, fetch(batch, year, cache / f"{start}-{year}.json")
            ):
                hours[i].append(pd.DataFrame(place["hourly"]))
                elevation[i] = place["elevation"]
        for i, frames in hours.items():
            h = pd.concat(frames)
            h = h[pd.to_datetime(h.time).dt.hour.between(12, 16)].dropna()
            at = apparent_temperature(
                h.temperature_2m, h.relative_humidity_2m, h.wind_speed_10m
            )
            rows.append(
                {
                    "lon": points.lon[i],
                    "lat": points.lat[i],
                    "elevation_m": elevation[i],
                    "air_c": h.temperature_2m.mean(),
                    "feels_c": at.mean(),
                    "rh_pct": h.relative_humidity_2m.mean(),
                    "wind_ms": h.wind_speed_10m.mean(),
                    "hours": len(h),
                }
            )
        print(f"{start + len(batch)}/{len(points)}")
    out = pd.DataFrame(rows).round(2)
    out["gap_c"] = (out.feels_c - out.air_c).round(2)
    out.to_csv(OUT, index=False)
    print(out.describe().round(1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
