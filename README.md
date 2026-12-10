# Women and work in Pakistan: district and trend dashboards

Two linked dashboards built from the Pakistan Bureau of Statistics **Labour Force Survey (LFS)**.

**Districts, 2020-21:** https://danyalkhattak-git.github.io/pakistan-district-explorer/
**Trends, 2001-02 to 2024-25:** https://danyalkhattak-git.github.io/pakistan-district-explorer/trends.html

![District dashboard](screenshot_districts.png)

## Districts, 2020-21

Women's employment, unpaid farm work, public-sector jobs and education across **131 districts**, from LFS 2020-21 (the first LFS round representative at district level).

- Choose an indicator and a province; click any district on the map, a chart or the table for its profile.
- Panels: district map; an at-a-glance scorecard placing the district among all 131 districts on eight indicators; districts ranked within each province; spread within provinces (box plots); any two indicators against each other, coloured by province; women against men in every district, against a 45-degree parity line; gender parity index (women's rate ÷ men's) by province for employment, literacy and degrees; type of work; sortable table with CSV download.
- Life course: employment, literacy, degree holding and marriage by 10-year age group for the provinces, Pakistan and the chosen district, with the middle half of districts shaded; a district map of any of these at any age group (for example, women aged 15-24 who have married); younger against older women in every district (literacy, degrees).

## Trends, 2001-02 to 2024-25

Twenty charts on participation, the life course, change across time, type of work, the public sector and pay, from 13 pooled and harmonised LFS rounds: line, dumbbell, grouped bars, heatmaps, small multiples, birth-cohort lines, change bars, 100% stacked area, waffle, diverging bars, area, 100% stacked bars, back-to-back bars, confidence ribbon, box plots, grouped columns, forest plot and waterfall. The life-course section shows eight indicators by age group in 2001-02, 2012-13 and 2024-25, follows women born in each decade from the 1950s to the 2000s as they age, and maps the change at each age. Every chart, headline figure and caption can be switched to a province (Punjab, Sindh, KP, Balochistan) and to urban or rural areas; estimates from fewer than 50 survey cases are left out.

![Trends dashboard](screenshot_trends.png)

## Method

- Estimates are weighted with the LFS survey weights.
- Employment rate: employed people as a share of the population aged 15-64. Unpaid farm family work: contributing family workers in agriculture. Public sector: federal, provincial and local government and public enterprises.
- District values with fewer than 50 sample cases in the denominator are suppressed.
- Life course: birth cohort = survey year minus age, in 10-year bands; the cohort lines pool all 13 rounds within each cohort and 5-year age group. Ever married: married, widowed or divorced.
- Adjusted pay gaps and public-sector premiums come from weighted regressions of log monthly earnings on sex or sector, education, age, urban/rural and province, with standard errors clustered by primary sampling unit; the decomposition is a pooled Oaxaca-Blinder decomposition.
- 2024-25 earnings are left out of the pay charts pending checks: reported values in that round are heavily rounded and the gender gap shifts abruptly.
- District boundaries are for illustration only; Islamabad is grouped with Punjab, as in the boundary file.

## Files

| File | Contents |
|---|---|
| `index.html` | District dashboard (data embedded) |
| `trends.html` | Trends dashboard (charts embedded) |
| `lfs2021_districts.csv` | District table, LFS 2020-21: weighted sums and sample counts |
| `lfs_trends.csv` | Indicators by round, province, urban/rural and sex, 2001-02 to 2024-25 |
| `lfs_lifecourse.csv` | Indicators by age group and birth cohort, by round, province, urban/rural and sex |
| `districts.topojson` | District boundaries |
| `build_district_data.py` | LFS 2020-21 microdata → `lfs2021_districts.csv` |
| `build_site.py` | `lfs2021_districts.csv` and boundaries → data embedded in `index.html` |
| `build_lifecourse_data.py` | Pooled, harmonised LFS microdata → `lfs_lifecourse.csv` |
| `build_trends.py` | `lfs_trends.csv` and `lfs_lifecourse.csv` → `trends.html` |

## Rebuild

```bash
pip install pandas numpy plotly
python build_district_data.py path/to/LFS2020-21.dta
python build_lifecourse_data.py path/to/LFS_harmonised_final.dta
python build_site.py
python build_trends.py
```

The LFS microdata are not included; they are available from the Pakistan Bureau of Statistics. `lfs_trends.csv` is produced from the pooled, harmonised microdata (13 rounds) by a separate pipeline.

## Author

Danyal Khattak. Data: Pakistan Bureau of Statistics, Labour Force Survey 2001-02 to 2024-25.
