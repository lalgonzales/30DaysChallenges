# 30 Days Challenges

Maps and charts made one a day for the [#30DayMapChallenge](https://30daymapchallenge.com/) (November) and the [#30DayChartChallenge](https://30daychartchallenge.org/) (April), with open data from Honduras and beyond.

**Site:** https://lalgonzales.github.io/30DaysChallenges/ (each page is the notebook behind a map or chart, with its sources).

## Layout

| Path | What it holds |
|---|---|
| `maps/2026/dayNN/` | One folder per day of the 2026 map challenge: the notebook, its Markdown source, the images (`-en`, `-es`) and any small script or table it needs |
| `chart/2025/dayNN/` | Days of the 2025 chart challenge |
| `src/mapfurniture/` | Scale bar and north arrow shared by the map notebooks |
| `tools/build_notebooks.py` | Builds each notebook's `.ipynb` from its `.md` source (jupytext) |
| `references.bib` | Sources cited in the notebooks |
| `_quarto.yml`, `index.qmd` | The site (Quarto); `.github/workflows/site.yml` publishes it from `main` |

## Run it

Needs [uv](https://docs.astral.sh/uv/). Some notebooks also call GDAL's command-line tools.

```sh
uv sync                                  # Python, the notebooks' libraries and mapfurniture
uv run tools/build_notebooks.py          # rebuild every .ipynb from its .md
uv run pytest                            # tests of mapfurniture
quarto render                            # the site, into _site/ (notebooks are not re-run)
```

Each notebook downloads its own data from the source it cites; the notebooks keep their outputs, so the site builds without running them.

## mapfurniture

The scale bar and north arrow are a small package, installable outside this repo:

```sh
uv add "mapfurniture @ git+https://github.com/lalgonzales/30DaysChallenges"
```

```python
from mapfurniture import add_north_arrow, add_scale_bar

add_scale_bar(ax)  # after the data is plotted and the limits set
add_north_arrow(ax)
```

Both assume a projected CRS in metres (e.g. UTM).

## Data and AI

Every map credits its data sources on the image and in its notebook. The maps are made in Python with AI help; each post and notebook says how.

## License

Code under the [MIT License](LICENSE). Data stays under the license of its source.
