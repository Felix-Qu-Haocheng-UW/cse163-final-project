"""Felix Qu and Nathan Zhao: economic development and health analysis.

Run `python analysis.py` from the project folder. Reads the OWID CSVs in
data/ and writes every table and figure to output/.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.stats.weightstats import ztest

import data_processing as dp

DATA_DIR = 'data'
OUTPUT_DIR = 'output'


def out_path(filename):
    """Return the path of a file inside the output folder."""
    return os.path.join(OUTPUT_DIR, filename)


def summarize(data, columns, name):
    """Save size, per-column missingness and seven-number summaries."""
    print(name, data.shape)
    print(data.isna().sum())
    data[columns].describe().to_csv(out_path(name + '_summary.csv'))
    data.isna().sum().to_csv(out_path(name + '_missing.csv'))


def scatter(data, x, y, xlabel, ylabel, title, filename):
    """Save a labeled scatterplot with one point per country."""
    sns.relplot(data=data, x=x, y=y, height=3.2, aspect=1.65)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path(filename), dpi=180)
    plt.close('all')


def histogram(data, x, xlabel, title, filename):
    """Save a labeled histogram of one column."""
    sns.histplot(data=data, x=x)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path(filename), dpi=180)
    plt.close('all')


def mean_change_test(values):
    """Test a zero mean change under the independent-country model."""
    return ztest(values, value=0)


def validate_changes(data):
    """Save conditional mean-change tests and diagnostic histograms.

    These tests do not test GDP-health associations or causation.
    Country independence cannot be established from these data.
    """
    results = []
    for column in ['life_change', 'mortality_change']:
        values = data[column]
        assert values.count() == len(values)
        assert values.std() > 0
        statistic, pvalue = mean_change_test(values)
        results.append([column, len(values), values.mean(),
                        statistic, pvalue, 0.05 / 2])
        histogram(data, column, column + ' (2020 minus 2000)',
                  'Distribution of within-country changes',
                  column + '_diagnostic.png')
    result = pd.DataFrame(results, columns=[
        'variable', 'n', 'mean_change', 'z', 'p', 'threshold'])
    result.to_csv(out_path('validity.csv'), index=False)
    return result


def describe_inputs(raw, cleaned):
    """Print raw sizes and missingness; save cleaned-table summaries."""
    for name in raw:
        print(name, 'raw shape:', raw[name].shape)
        print('Raw missing values:', raw[name].isna().sum())
        summarize(cleaned[name], [name], name)


def describe_panels(panels):
    """Save every merged country-year panel with its summaries."""
    names = ['gdp_life', 'gdp_mortality', 'all_three']
    for table, name in zip(panels, names):
        summarize(table, list(table.columns[3:]), name + '_panel')
        table.to_csv(out_path(name + '_panel.csv'), index=False)


def make_figures(gl, gm, delta):
    """Save figures 1-6 for the 2020 samples and the change table."""
    gdp_label = 'GDP per capita (2021 int. $)'
    mortality_label = 'Deaths before age 5 per 100 live births'
    scatter(gl, 'gdp_pc', 'life_exp', gdp_label, 'Life expectancy (years)',
            'GDP and life expectancy, 2020', 'figure1.png')
    histogram(gl, 'life_exp', 'Life expectancy (years)',
              'Life expectancy distribution, GDP-matched countries, 2020',
              'figure2.png')
    scatter(gm, 'gdp_pc', 'child_mortality', gdp_label, mortality_label,
            'GDP and child mortality, 2020', 'figure3.png')
    histogram(gm, 'child_mortality', mortality_label,
              'Child mortality distribution, GDP-matched countries, 2020',
              'figure4.png')
    scatter(delta, 'gdp_change_pct', 'life_change',
            'GDP per capita change (%)', 'Life expectancy change (years)',
            'GDP and longevity changes', 'figure5.png')
    scatter(delta, 'gdp_change_pct', 'mortality_change',
            'GDP per capita change (%)', 'Child mortality change (points)',
            'GDP and mortality changes, 2000-2020', 'figure6.png')


def main():
    """Load, check, merge, summarize and graph all research datasets."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    raw = dp.load_raw(DATA_DIR)
    cleaned = dp.clean_all(raw)
    describe_inputs(raw, cleaned)
    panels = dp.build_panels(cleaned)
    describe_panels(panels)
    gl, gm, panel = panels
    gl = gl[gl['Year'] == 2020].dropna()
    gm = gm[gm['Year'] == 2020].dropna()
    delta = dp.changes(panel)
    summarize(gl, ['gdp_pc', 'life_exp'], 'gdp_life_2020')
    summarize(gm, ['gdp_pc', 'child_mortality'], 'gdp_mortality_2020')
    summarize(delta, ['gdp_change_pct', 'life_change', 'mortality_change'],
              'changes')
    delta.to_csv(out_path('changes.csv'), index=False)
    print(validate_changes(delta))
    make_figures(gl, gm, delta)


if __name__ == '__main__':
    main()
