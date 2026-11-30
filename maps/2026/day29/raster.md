---
title: "Honduras's tallest trees stand in its protected areas"
subtitle: "#30DayMapChallenge 2026 · Day 29 · Raster"
author: "Luis Alfredo López Gonzales"
date: 2026-11-29
image: day29-raster-en.png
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

# Raster

Today's theme is *Raster*: "Do something cool with pixels."

Every pixel of this map is a tree-height estimate. The ETH Global Canopy Height
map [@lang2023] gives, for each 10 m pixel of the Earth's land in 2020, the
height of the canopy top. A deep learning model learned it from two satellites:
GEDI, a laser on the International Space Station that measures tree height
along sparse tracks, and Sentinel-2, whose images cover everything. The model
fills the gaps between the laser tracks from what the images look like.

Over Honduras, the question is where the tallest canopies are. The protected
areas are ICF's layer [@icf-areas-protegidas] and the country's outline is
ICF's municipal boundaries layer [@icf-limite-municipios] dissolved into one
shape, both from the ICF GeoServer [@icf-geoserver].

## The data

The map comes in 3° × 3° tiles, about 36,000 pixels a side. Six of them cover
Honduras, about 1.2 GB in total. They are downloaded once to
`private/day29-cache/` (left out of the repository) and joined into one virtual
mosaic with GDAL [@gdal].

```python
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform
from shapely.geometry import box

sys.path.append("../..")  # maps/, for the shared scale bar and north arrow
from cartography import add_north_arrow, add_scale_bar

CRS = 32616  # WGS 84 / UTM zone 16N, in metres
CELL = 100  # metres, the map's pixel
NODATA = 255
WFS = "https://geoserver.icf.gob.hn/icfpub/wfs"
ETH = (
    "https://libdrive.ethz.ch/index.php/s/cO8or7iOe5dT2Rt/download"
    "?path=%2F3deg_cogs&files=ETH_GlobalCanopyHeight_10m_2020_{tile}_Map.tif"
)
TILES = ["N12W090", "N12W087", "N12W084", "N15W090", "N15W087", "N15W084"]
CACHE = Path("../../../private/day29-cache")
CACHE.mkdir(parents=True, exist_ok=True)

for tile in TILES:
    path = CACHE / f"ETH_GlobalCanopyHeight_10m_2020_{tile}_Map.tif"
    if not path.exists():
        subprocess.run(
            ["curl", "-sSL", "--fail", "-o", str(path), ETH.format(tile=tile)],
            check=True,
        )
mosaic = CACHE / "chm.vrt"
subprocess.run(
    ["gdalbuildvrt", "-q", "-overwrite", str(mosaic)]
    + [str(CACHE / f"ETH_GlobalCanopyHeight_10m_2020_{t}_Map.tif") for t in TILES],
    check=True,
)


def wfs(layer: str) -> gpd.GeoDataFrame:
    return gpd.read_file(
        f"{WFS}?service=WFS&version=2.0.0&request=GetFeature"
        f"&typeNames={layer}&outputFormat=application/json"
    ).to_crs(CRS)


honduras = wfs("limite_municipales_gp").dissolve()
# Close the slivers between municipalities, which would draw as inner lines
honduras["geometry"] = honduras.buffer(100).buffer(-100)
# Marine zones fall outside the raster; only the land part counts and is drawn
protected = gpd.clip(wfs("areas_protegidas_gp"), honduras)
```

## From 10 m to 100 m

At 10 m, Honduras is over a billion pixels. For the whole country, each map
pixel is the mean of the 10 × 10 original pixels inside it, projected to UTM
zone 16N and cut to the outline. Pixels without an estimate (lakes, clouds in
every 2020 image) stay empty.

```python
outline = CACHE / "honduras.gpkg"
honduras.to_file(outline)
chm_path = CACHE / f"chm-{CELL}m.tif"
subprocess.run(
    ["gdalwarp", "-q", "-overwrite", "-t_srs", f"EPSG:{CRS}"]
    + ["-tr", str(CELL), str(CELL), "-r", "average"]
    + ["-cutline", str(outline), "-crop_to_cutline", "-dstnodata", str(NODATA)]
    + ["-multi", "-wo", "NUM_THREADS=ALL_CPUS", str(mosaic), str(chm_path)],
    check=True,
)
with rasterio.open(chm_path) as src:
    chm = src.read(1).astype(float)
    transform = src.transform
    left, bottom, right, top = src.bounds
chm[chm == NODATA] = np.nan
land = ~np.isnan(chm)
print(f"{land.sum() * CELL**2 / 1e6:,.0f} km² with an estimate")
print(
    "Canopy height percentiles (5, 25, 50, 75, 95):",
    np.percentile(chm[land], [5, 25, 50, 75, 95]).round(0),
)
```

## Where the tall trees are

Tall here means a canopy top of 30 m or more. The original paper found that
only 34% of the world's canopies that tall lie in protected areas [@lang2023].
In Honduras:

```python
in_protected = (
    rasterize(
        ((geom, 1) for geom in protected.geometry),
        out_shape=chm.shape,
        transform=transform,
    )
    == 1
)
share_land = (land & in_protected).sum() / land.sum()
print(f"Protected areas cover {share_land:.0%} of the land with an estimate")
for height in (25, 30, 35):
    tall = land & (chm >= height)
    print(
        f"≥ {height} m: {tall.sum() * CELL**2 / 1e6:6,.0f} km², "
        f"{(tall & in_protected).sum() / tall.sum():.0%} inside protected areas"
    )
TALL = 30
tall = land & (chm >= TALL)
share_tall = (tall & in_protected).sum() / tall.sum()
```

Which protected areas hold the most of it (each area's zones joined into one
shape, counted only inside its own bounding window):

```python
def tall_km2(geom) -> float:
    window = (
        from_bounds(*geom.bounds, transform=transform).round_offsets().round_lengths()
    )
    inside = rasterize(
        [(geom, 1)],
        out_shape=(window.height, window.width),
        transform=window_transform(window, transform),
    )
    return (tall[window.toslices()] & (inside == 1)).sum() * CELL**2 / 1e6


by_area = protected.dissolve("nomb_ap")
by_area.geometry.apply(tall_km2).sort_values(ascending=False).head(6).round(0)
```

The tall canopies are the broadleaf forests of La Mosquitia (Río Plátano,
Patuca, Tawahka Asangni) and of the Nombre de Dios range (Pico Bonito). This
says where the tall trees stand, not why: many of these areas were declared
where the large forests already were. And the heights are a model's estimate
for 2020, not a field inventory.

## Pixels at their own size

To show what a pixel is, the inset takes 500 m × 500 m of the original 10 m map, with
no averaging, from the 10 km block with the most canopy of 35 m or more.

```python
BLOCK = 10_000 // CELL
rows, cols = chm.shape[0] // BLOCK, chm.shape[1] // BLOCK
dense = (
    (land & (chm >= 35))[: rows * BLOCK, : cols * BLOCK]
    .reshape(rows, BLOCK, cols, BLOCK)
    .sum(axis=(1, 3))
)
r, c = np.unravel_index(dense.argmax(), dense.shape)
centre = gpd.GeoSeries(
    [
        box(
            left + (c + 0.5) * BLOCK * CELL - 250,
            top - (r + 0.5) * BLOCK * CELL - 250,
            left + (c + 0.5) * BLOCK * CELL + 250,
            top - (r + 0.5) * BLOCK * CELL + 250,
        )
    ],
    crs=CRS,
)
zoom_box = centre.iloc[0]
with rasterio.open(mosaic) as src:
    window = from_bounds(*centre.to_crs(4326).total_bounds, transform=src.transform)
    zoom = src.read(1, window=window).astype(float)
zoom[zoom == NODATA] = np.nan
spot = gpd.sjoin(
    gpd.GeoDataFrame(geometry=centre), protected, predicate="intersects"
).nomb_ap.iloc[0]
print(
    f"{zoom.shape[1]} × {zoom.shape[0]} pixels in {spot}, up to {np.nanmax(zoom):.0f} m"
)
```

## The map

```python
plt.rcParams["font.family"] = "Source Sans 3"
BG, INK, INK_2, LINE = "#0d1210", "#eef0e6", "#a3ab9f", "#f3e3b5"
CMAP = LinearSegmentedColormap.from_list(
    "canopy", ["#1c231d", "#33503a", "#4f8a4a", "#9ccc5c", "#effa9a"]
)
VMAX = 40
extent = [left, right, bottom, top]

TEXT = {
    "en": {
        "title": "Honduras's tallest trees\nstand in its protected areas",
        "fact": (
            f"{share_tall:.0%} of the canopy {TALL} m or taller is inside a protected\n"
            f"area, which cover {share_land:.0%} of the country. Worldwide: 34%."
        ),
        "bar": "Canopy height in 2020, m (model estimate)",
        "protected": "Protected areas (ICF)",
        "zoom": f"500 m × 500 m in {spot},\nat 10 m: each square is a pixel",
        "credits": (
            "Data: ETH Global Canopy Height 2020, 10 m (Lang et al. 2023), averaged to "
            "100 m · Protected areas and municipal boundaries: ICF GeoServer · "
            "UTM zone 16N\nLuis Alfredo López Gonzales · #30DayMapChallenge Day 29 · "
            "Raster · made in Python with AI help"
        ),
    },
    "es": {
        "title": "Los árboles más altos de Honduras\nestán en sus áreas protegidas",
        "fact": (
            f"El {share_tall * 100:.0f} % del dosel de {TALL} m o más está dentro de un\n"
            f"área protegida, que cubren el {share_land * 100:.0f} % del país. En el mundo: 34 %."
        ),
        "bar": "Altura del dosel en 2020, m (estimación de un modelo)",
        "protected": "Áreas protegidas (ICF)",
        "zoom": f"500 m × 500 m en {spot},\na 10 m: cada cuadro es un píxel",
        "credits": (
            "Datos: ETH Global Canopy Height 2020, 10 m (Lang et al. 2023), promediado a "
            "100 m · Áreas protegidas y límites municipales: GeoServer del ICF · "
            "UTM zona 16N\nLuis Alfredo López Gonzales · #30DayMapChallenge Día 29 · "
            "Raster · hecho en Python con ayuda de IA"
        ),
    },
}


def draw_map(lang: str) -> plt.Figure:
    text = TEXT[lang]
    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    ax = fig.add_axes([0.01, 0.06, 0.98, 0.93])
    ax.set_facecolor(BG)
    ax.imshow(chm, cmap=CMAP, vmin=0, vmax=VMAX, extent=extent, interpolation="nearest")
    protected.dissolve().boundary.plot(ax=ax, color=LINE, lw=0.9)
    honduras.boundary.plot(ax=ax, color=INK_2, lw=0.4)
    pad = 20_000
    ax.set_xlim(left - pad, right + pad)
    ax.set_ylim(bottom - pad, top + 5.5 * pad)
    ax.set_aspect("equal")
    ax.set_axis_off()

    t = ax.transAxes
    ax.text(
        0.02,
        0.97,
        text["title"],
        transform=t,
        fontsize=27,
        weight="bold",
        color=INK,
        va="top",
        linespacing=1.05,
    )

    # The inset: 500 m at 10 m, in the sea south-east of the mainland, linked to its place on the map
    iax = fig.add_axes([0.64, 0.09, 0.17, 0.25])
    iax.imshow(zoom, cmap=CMAP, vmin=0, vmax=VMAX, interpolation="nearest")
    iax.set_xticks([])
    iax.set_yticks([])
    for spine in iax.spines.values():
        spine.set_color(INK)
    iax.set_title(text["zoom"], fontsize=10.5, color=INK, loc="left")
    ax.plot(*zoom_box.exterior.xy, color=INK, lw=1)
    cx, cy = zoom_box.centroid.x, zoom_box.centroid.y
    ax.annotate(
        "",
        xy=(cx - 1000, cy - 1000),
        xytext=(0.64, 0.34),
        textcoords="figure fraction",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8},
    )

    cax = fig.add_axes([0.05, 0.17, 0.22, 0.022])
    bar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, VMAX)),
        cax=cax,
        orientation="horizontal",
        ticks=range(0, VMAX + 1, 10),
        extend="max",
    )
    bar.outline.set_visible(False)
    bar.ax.axvline(TALL, color=INK, lw=1.2)
    bar.ax.tick_params(labelsize=9.5, colors=INK_2, length=0)
    bar.ax.set_title(text["bar"], fontsize=10.5, color=INK, loc="left")
    fig.text(0.05, 0.095, text["fact"], fontsize=11.5, color=INK, linespacing=1.3)
    fig.lines.append(
        plt.Line2D(
            [0.05, 0.075], [0.075, 0.075], color=LINE, lw=1.2, transform=fig.transFigure
        )
    )
    fig.text(0.08, 0.075, text["protected"], fontsize=10, color=INK_2, va="center")

    add_scale_bar(ax, loc="lower center", color=INK_2)
    add_north_arrow(ax, xy=(0.95, 0.42), color=INK_2)
    fig.text(0.02, 0.015, text["credits"], fontsize=8.5, color=INK_2)
    return fig


for lang in ("en", "es"):
    fig = draw_map(lang)
    fig.savefig(f"day29-raster-{lang}.png", dpi=200, facecolor=BG)
    plt.close(fig)
```

![Honduras's tallest trees stand in its protected areas](day29-raster-en.png)

## References

::: {#refs}
:::
