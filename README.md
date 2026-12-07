# Economic Development and Health

CSE 163 final project by Felix Qu and Nathan Zhao.

We study how GDP per capita relates to life expectancy and child mortality
across countries in 2020, and whether countries whose GDP grew faster from
2000 to 2020 saw larger health improvements.

## 1. Requirements

- Python 3.9 or newer
- The libraries listed in `requirements.txt`: pandas, numpy, scipy,
  seaborn, matplotlib, statsmodels and flake8

Install them from the project folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, replace the second line with `.venv\Scripts\activate`.

## 2. Data

The three datasets are already in the `data/` folder, as downloaded from
Our World in Data on November 14, 2026. No download is needed to reproduce
the report.

To download fresh copies instead, save each link below into `data/` under
exactly the file name shown. Newer downloads may differ slightly from the
report because the sources are revised over time.

| File name | Link |
|---|---|
| `gdp-per-capita-worldbank.csv` | https://ourworldindata.org/grapher/gdp-per-capita-worldbank.csv |
| `life-expectancy.csv` | https://ourworldindata.org/grapher/life-expectancy.csv |
| `child-mortality.csv` | https://ourworldindata.org/grapher/child-mortality.csv |

## 3. Files

| File | What it does |
|---|---|
| `data_processing.py` | Loads the three CSVs, keeps country rows for 2000-2020, merges them on country code and year, and computes each country's 2000-2020 changes. Not run directly; imported by the other two files. |
| `analysis.py` | The runnable program. Produces every table and figure in the report: summaries, correlations with bootstrap intervals, GDP-quartile tables, the question 3 change analysis, sensitivity checks and the z-tests. |
| `test_project.py` | Tests for both modules, using small hand-checkable tables and the files in `test_data/`. |
| `data/` | The three real datasets. |
| `test_data/` | Three tiny invented CSVs used only by the tests. They are not real data and are never used in the analysis. |
| `requirements.txt` | Library list for `pip install -r`. |

## 4. Reproduce the results

Run every command from the project folder (the folder containing this
README), because the code reads `data/` by relative path.

1. Run the analysis. It takes under a minute and prints each table as it
   goes.

   ```
   python analysis.py
   ```

2. Find the results in the `output/` folder (38 files). The main ones:

   | Output file | Contents |
   |---|---|
   | `level_correlations.csv` | Questions 1 and 2: Pearson and Spearman correlations with 95% bootstrap intervals, plus the correlation between the two health measures |
   | `life_exp_by_gdp_quartile.csv`, `child_mortality_by_gdp_quartile.csv` | Health outcomes by 2020 GDP quartile |
   | `q1_log_gdp_life.png`, `q2_log_gdp_mortality.png` | Question 1 and 2 figures |
   | `change_correlations.csv` | Question 3: GDP growth against each health change |
   | `change_correlations_by_quartile.csv`, `median_changes_by_quartile.csv` | Question 3 within quartiles of 2000 GDP |
   | `q3_growth_*.png` | Question 3 figures |
   | `sensitivity.csv` | Results with 2019 as the end year and with extreme GDP values removed |
   | `anomaly_sensitivity.csv` | Pooled summaries with and without Central African Republic 2009 |
   | `validity.csv`, `*_diagnostic.png` | z-tests of mean change and their histograms |
   | `*_summary.csv`, `*_missing.csv` | Seven-number summaries and missing-value counts for every table |

3. Run the tests. The last line printed should be `All tests passed.`

   ```
   python test_project.py
   ```

4. Check code style. No output means it passes.

   ```
   flake8 data_processing.py analysis.py test_project.py
   ```

## 5. Notes

- Results are repeatable: the bootstrap uses a fixed seed (`SEED` at the
  top of `analysis.py`) and 1,000 resamples (`REPLICATES`).
- Each run creates `output/` if it does not exist and writes or overwrites
  the files in it. Files from earlier runs that the code no longer produces
  are not deleted, so remove `output/` first for a clean comparison. The
  folder is not stored in the repository.
- No data values are edited by hand; all cleaning is done in
  `data_processing.py`.
