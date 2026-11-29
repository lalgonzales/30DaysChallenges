---
title: "Where Honduras feels hotter than it is"
subtitle: "#30DayMapChallenge 2026 · Day 28 · Senses: Feeling"
author: "Luis Alfredo López Gonzales"
date: 2026-11-28
image: day28-feeling-en.png
bibliography: ../../../references.bib
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.6
  kernelspec:
    display_name: 30dayschallenges (3.12.12)
    language: python
    name: python3
---

# Senses: Feeling

Today's theme is *Senses: Feeling*: "The most abstract of the senses series.
How would you map a feeling?"

Heat is felt through the skin, not read on a thermometer. Two afternoons at
32 °C don't feel the same: humid air keeps sweat from cooling the body, and
wind carries heat away. The weather forecast calls the result *sensación
térmica*, the apparent temperature. This map shows where in Honduras the
afternoon feels hotter than the air is, and where it feels cooler.

The weather is ERA5-Land [@era5-land] for temperature and humidity and ERA5
[@era5] for wind, both from the Copernicus Climate Change Service, read through
Open-Meteo's historical weather API [@zippenfenig2024]. The country's outline
is ICF's municipal boundaries layer [@icf-limite-municipios] dissolved into
one shape, from the ICF GeoServer [@icf-geoserver].

## The data

`feels_like.py` downloads the hourly temperature, relative humidity and wind
at 10 m for a point every 0.1° (ERA5-Land's own grid, about 11 km) inside
Honduras, for April and May, the hottest months, of 2023, 2024 and 2025. It
keeps the afternoon hours (12:00 to 16:00, local time) and averages, at each
point, the air temperature and the apparent temperature. The result is
`feels-like.csv`, one row per point.

The apparent temperature is Steadman's [@steadman1994], in the version for the
shade that the Australian Bureau of Meteorology publishes:

$$AT = T + 0.33\,e - 0.70\,v - 4.00$$

with $T$ the air temperature (°C), $e$ the water vapour pressure (hPa, from
temperature and relative humidity) and $v$ the wind speed (m/s). Humidity
raises it, wind lowers it. Sun is left out: the map compares places, not a
person standing in the sun.

```python
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import TwoSlopeNorm
from shapely.geometry import Point, box

sys.path.append("../..")  # maps/, for the shared scale bar and north arrow
from cartography import add_north_arrow, add_scale_bar

CRS = 32616  # WGS 84 / UTM zone 16N, in metres
STEP = 0.1  # degrees, the grid of feels_like.py
WFS = "https://geoserver.icf.gob.hn/icfpub/wfs"

points = pd.read_csv("feels-like.csv")
municipalities = gpd.read_file(
    f"{WFS}?service=WFS&version=2.0.0&request=GetFeature"
    "&typeNames=limite_municipales_gp&outputFormat=application/json"
)
honduras = municipalities.dissolve().to_crs(4326)
points.describe().round(1)
```

A quick check of the formula on the mean afternoon of the lowlands (31.6 °C,
56 % humidity, 3.4 m/s of wind):

```python
def apparent_temperature(t, rh, v):
    e = rh / 100 * 6.105 * np.exp(17.27 * t / (237.7 + t))
    return t + 0.33 * e - 0.70 * v - 4.00


round(apparent_temperature(31.6, 56, 3.4), 1)
```

Close to the 33.6 °C the lowland points give on average. It doesn't have to
match exactly: the mean of the hourly values isn't the value of the mean hour.

## Hotter in the valleys, cooler in the mountains

The gap is the apparent temperature minus the air temperature. By elevation:

```python
bands = pd.cut(
    points.elevation_m,
    [-1, 200, 600, 1000, 1500, 3000],
    labels=["0-200 m", "200-600 m", "600-1000 m", "1000-1500 m", "> 1500 m"],
)
points.groupby(bands, observed=True)[
    ["air_c", "feels_c", "gap_c", "rh_pct", "wind_ms"]
].mean().round(1)
```

Below 200 m the afternoon feels 2 °C hotter than it is; above 1500 m, 1.4 °C
cooler, because the air up there is dry. The two extremes:

```python
points.sort_values("gap_c").iloc[[0, -1]]
```

The largest gap is on the Caribbean coast near Tela, almost +3.7 °C: hot and
humid, with little wind; the coast from Puerto Cortés to Tela and the Sula
valley follow close. The smallest is the cell of La Tigra, at 2,199 m next to
Tegucigalpa, near −2.9 °C. Some towns, from the nearest grid point:

```python
TOWNS = {
    "San Pedro Sula": (-88.0, 15.5),
    "Choluteca": (-87.2, 13.3),
    "Puerto Lempira": (-83.8, 15.2),
    "Roatán": (-86.4, 16.4),
    "Tegucigalpa": (-87.2, 14.1),
    "Juticalpa": (-85.9, 14.7),
}
nearest = {
    name: ((points.lon - x) ** 2 + (points.lat - y) ** 2).idxmin()
    for name, (x, y) in TOWNS.items()
}
towns = points.loc[list(nearest.values())].set_axis(list(nearest))
towns[["elevation_m", "air_c", "feels_c", "gap_c", "rh_pct", "wind_ms"]]
```

Choluteca is the hottest by the thermometer, above 35 °C, but its air is drier
than San Pedro Sula's, so it gains less (+1.7 against +2.8 °C). On the coast
and the islands the wind takes some of it back: Roatán has the most humid air
of the list and 7 m/s of wind, and gains less than a degree. Tegucigalpa and
Juticalpa feel the same as they are.

Two limits. The grid is about 11 km, so a city isn't separated from its
outskirts, and the island and coast points mix land and sea. And these are
three hot seasons in the shade; in the sun, every afternoon feels hotter.

## The map

Each point is drawn as its 0.1° cell, cut to the country's outline. Red cells
feel hotter than the air, blue cells cooler.

```python
cells = gpd.GeoDataFrame(
    points,
    geometry=[
        box(x - STEP / 2, y - STEP / 2, x + STEP / 2, y + STEP / 2)
        for x, y in zip(points.lon, points.lat)
    ],
    crs=4326,
)
cells = gpd.clip(cells, honduras).to_crs(CRS)
outline = honduras.to_crs(CRS)
outline["geometry"] = outline.buffer(100).buffer(-100).simplify(150)
x0, y0, x1, y1 = outline.total_bounds
pad = 25_000
```

```python
plt.rcParams["font.family"] = "Source Sans 3"
BG, INK, INK_2 = "#f4f1ea", "#1d2b33", "#5d676d"
CMAP = plt.get_cmap("RdBu_r")
NORM = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=4)
HALO = [patheffects.withStroke(linewidth=3, foreground=BG)]
HOT, COOL = CMAP(NORM(3.5)), CMAP(NORM(-2.8))
TOP_GAP = points.gap_c.max()
LOW_GAP = points.gap_c.min()

TEXT = {
    "en": {
        "title": "Where does Honduras feel hotter than it is?",
        "subtitle": (
            "Apparent minus air temperature, afternoons (12:00-16:00) of April "
            "and May, 2023-2025.\nHumid air makes the heat feel stronger; wind "
            "and dry mountain air soften it."
        ),
        "hot": f"+{TOP_GAP:.1f} °C\nfeels hotter\non the coast near Tela",
        "cool": f"{LOW_GAP:.1f} °C\nfeels cooler\nin La Tigra",
        "bar": "Feels hotter (+) or cooler (−) than the air, °C",
        "credits": (
            "Data: ERA5-Land and ERA5 (Copernicus Climate Change Service) via "
            "Open-Meteo · Apparent temperature in the shade: Steadman (1994) · "
            "Outline: ICF municipal boundaries, dissolved (ICF GeoServer) · UTM zone 16N\n"
            "Luis Alfredo López Gonzales · #30DayMapChallenge Day 28 · "
            "Senses: Feeling · made in Python with AI help"
        ),
        "fmt": "{:+.1f} °C",
    },
    "es": {
        "title": "¿Dónde se siente más calor del que hace?",
        "subtitle": (
            "Sensación térmica menos temperatura del aire, tardes (12:00-16:00) "
            "de abril y mayo, 2023-2025.\nEl aire húmedo hace sentir más el "
            "calor; el viento y el aire seco de la montaña lo suavizan."
        ),
        "hot": f"+{TOP_GAP:.1f} °C\nse sienten de más\nen la costa, cerca de Tela",
        "cool": f"{LOW_GAP:.1f} °C\nse sienten de menos\nen La Tigra",
        "bar": "Se siente más (+) o menos (−) calor que el del aire, °C",
        "credits": (
            "Datos: ERA5-Land y ERA5 (Copernicus Climate Change Service) vía "
            "Open-Meteo · Sensación térmica a la sombra: Steadman (1994) · "
            "Contorno: límites municipales del ICF, disueltos (GeoServer del ICF) · UTM zona 16N\n"
            "Luis Alfredo López Gonzales · #30DayMapChallenge Día 28 · "
            "Senses: Feeling · hecho en Python con ayuda de IA"
        ),
        "fmt": "{:+.1f} °C",
    },
}


def utm(lon, lat):
    return gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(CRS).iloc[0]


def draw_map(lang: str) -> plt.Figure:
    text = TEXT[lang]
    fig = plt.figure(figsize=(12, 8.2), facecolor=BG)
    ax = fig.add_axes([0.01, 0.07, 0.98, 0.92])
    ax.set_facecolor(BG)
    cells.plot(ax=ax, column="gap_c", cmap=CMAP, norm=NORM, lw=0)
    outline.boundary.plot(ax=ax, color=INK, lw=0.8)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + 4.5 * pad)
    ax.set_aspect("equal")
    ax.set_axis_off()

    t = ax.transAxes
    ax.text(
        0.02,
        0.98,
        text["title"],
        transform=t,
        fontsize=25,
        weight="bold",
        color=INK,
        va="top",
    )
    ax.text(
        0.02, 0.915, text["subtitle"], transform=t, fontsize=12, color=INK_2, va="top"
    )

    for name, row in towns.iterrows():
        p = utm(row.lon, row.lat)
        ax.plot(p.x, p.y, "o", ms=4, color=INK, mec=BG, mew=0.8)
        left = name == "Tegucigalpa"  # its right side holds La Tigra's cell
        ax.text(
            p.x - 6000 if left else p.x + 6000,
            p.y + 5000,
            f"{name}\n" + text["fmt"].format(row.gap_c),
            fontsize=9.5,
            color=INK,
            path_effects=HALO,
            linespacing=0.95,
            ha="right" if left else "left",
        )

    for key, color, where, ha, va in (
        ("hot", HOT, (-87.75, 16.0), "center", "bottom"),
        ("cool", COOL, (-86.3, 13.45), "left", "top"),
    ):
        row = points.loc[
            points.gap_c.idxmax() if key == "hot" else points.gap_c.idxmin()
        ]
        cell, spot = utm(row.lon, row.lat), utm(*where)
        ax.annotate(
            text[key],
            xy=(cell.x, cell.y),
            xytext=(spot.x, spot.y),
            fontsize=12,
            color=color,
            weight="bold",
            ha=ha,
            va=va,
            path_effects=HALO,
            linespacing=1.0,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1, "shrinkB": 2},
        )

    cax = fig.add_axes([0.62, 0.17, 0.3, 0.022])
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=NORM, cmap=CMAP),
        cax=cax,
        orientation="horizontal",
        ticks=[-3, -2, -1, 0, 1, 2, 3, 4],
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9.5, colors=INK_2, length=0)
    bar.ax.set_title(text["bar"], fontsize=10.5, color=INK, loc="left")

    add_scale_bar(ax, loc="lower right", color=INK)
    add_north_arrow(ax, xy=(0.96, 0.3), color=INK)
    fig.text(0.02, 0.015, text["credits"], fontsize=8.5, color=INK_2)
    return fig


for lang in ("en", "es"):
    fig = draw_map(lang)
    fig.savefig(f"day28-feeling-{lang}.png", dpi=200, facecolor=BG)
    plt.close(fig)
```

![Where does Honduras feel hotter than it is?](day28-feeling-en.png)

## References

::: {#refs}
:::
