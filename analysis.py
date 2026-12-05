"""Felix Qu and Nathan Zhao: economic development and health analysis.

Run `python analysis.py` from the project folder. Reads the OWID CSVs in
data/ and writes every table and figure to output/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.weightstats import ztest

import data_processing as dp

DATA_DIR = 'data'
OUTPUT_DIR = 'output'
REPLICATES = 1000
SEED = 163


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


def correlations(data, x, y):
    """Return Pearson and Spearman correlations of x and y.

    Pearson measures straight-line association, so it is reported for raw
    values, for log(x), and for log(x) with log(y). Spearman uses ranks
    only and is the same on every one of those scales. x and y must be
    positive.
    """
    log_x = np.log(data[x])
    return {
        'n': len(data),
        'pearson_raw': stats.pearsonr(data[x], data[y])[0],
        'pearson_log_x': stats.pearsonr(log_x, data[y])[0],
        'pearson_log_both': stats.pearsonr(log_x, np.log(data[y]))[0],
        'spearman': stats.spearmanr(data[x], data[y])[0],
    }


def bootstrap_interval(data, x, y, replicates=REPLICATES, seed=SEED):
    """Return a 95% percentile bootstrap interval for the Spearman value.

    Each replicate draws len(data) rows (countries) with replacement and
    recomputes the correlation. The fixed seed makes the result repeatable.
    """
    rng = np.random.default_rng(seed)
    x_values = data[x].to_numpy()
    y_values = data[y].to_numpy()
    estimates = []
    for _ in range(replicates):
        rows = rng.integers(0, len(data), len(data))
        estimates.append(
            stats.spearmanr(x_values[rows], y_values[rows])[0])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return low, high


def association_row(label, data, x, y):
    """Return one labeled row of correlations with a bootstrap interval."""
    row = {'comparison': label, 'x': x, 'y': y}
    row.update(correlations(data, x, y))
    row['spearman_low'], row['spearman_high'] = bootstrap_interval(
        data, x, y)
    return row


def log_trend(data, y, log_y):
    """Fit y (or log10 y) on log10 GDP; return the fit and a drawn line.

    The line is returned as GDP values and predicted y values in original
    units, ready to plot.
    """
    log_gdp = np.log10(data['gdp_pc'])
    target = np.log10(data[y]) if log_y else data[y]
    fit = stats.linregress(log_gdp, target)
    grid = np.linspace(log_gdp.min(), log_gdp.max(), 100)
    predicted = fit.intercept + fit.slope * grid
    if log_y:
        predicted = 10 ** predicted
    return fit, 10 ** grid, predicted


def doubling_effect(fit, log_y, unit):
    """Describe the fitted change in y when GDP doubles."""
    step = fit.slope * np.log10(2)
    if log_y:
        return '{:+.0f}% per GDP doubling'.format(100 * (10 ** step - 1))
    return '{:+.1f} {} per GDP doubling'.format(step, unit)


def log_scatter(data, y, ylabel, title, filename, unit='', log_y=False):
    """Save y against GDP on a log axis with a fitted trend line.

    With log_y the y axis is also logarithmic and the trend is fitted on
    log y, which keeps predictions positive.
    """
    fit, line_x, line_y = log_trend(data, y, log_y)
    spearman = stats.spearmanr(data['gdp_pc'], data[y])[0]
    plt.figure(figsize=(5.3, 3.4))
    sns.scatterplot(data=data, x='gdp_pc', y=y, s=18, alpha=0.7)
    scale = 'log-log' if log_y else 'log GDP'
    plt.plot(line_x, line_y, color='black',
             label='Trend fitted on ' + scale)
    plt.xscale('log')
    if log_y:
        plt.yscale('log')
    plt.xlabel('GDP per capita (2021 int. $, log scale)')
    plt.ylabel(ylabel + (' (log scale)' if log_y else ''))
    plt.title(title)
    note = 'Spearman = {:.2f}\nPearson ({}) = {:.2f}\n{}\nn = {}'.format(
        spearman, scale, fit.rvalue, doubling_effect(fit, log_y, unit),
        len(data))
    rising = fit.slope > 0
    plt.text(0.03 if rising else 0.55, 0.97, note,
             transform=plt.gca().transAxes, va='top', fontsize=8)
    plt.legend(loc='lower right' if rising else 'lower left', fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path(filename), dpi=180)
    plt.close('all')


def quartile_table(data, column):
    """Return count, GDP range, mean and median of column by GDP quartile.

    Quartile 1 holds the lowest-GDP quarter of the rows in data.
    """
    labels = ['Q1 (lowest GDP)', 'Q2', 'Q3', 'Q4 (highest GDP)']
    groups = pd.qcut(data['gdp_pc'], 4, labels=labels)
    grouped = data.groupby(groups, observed=True)
    result = grouped['gdp_pc'].agg(['count', 'min', 'max'])
    result.columns = ['countries', 'gdp_min', 'gdp_max']
    result['mean'] = grouped[column].mean()
    result['median'] = grouped[column].median()
    result.index.name = 'gdp_quartile'
    return result


def analyze_levels(gl, gm, both):
    """Answer questions 1 and 2 and check health-measure interdependence.

    gl and gm are the 2020 GDP-life and GDP-mortality samples; both is the
    2020 sample that has all three indicators.
    """
    rows = [
        association_row('Q1: GDP and life expectancy, 2020', gl,
                        'gdp_pc', 'life_exp'),
        association_row('Q2: GDP and child mortality, 2020', gm,
                        'gdp_pc', 'child_mortality'),
        association_row('Life expectancy and child mortality, 2020', both,
                        'life_exp', 'child_mortality'),
    ]
    table = pd.DataFrame(rows)
    # log(x) is only meaningful for GDP, not for life expectancy as x
    table.loc[2, ['pearson_log_x', 'pearson_log_both']] = np.nan
    table.to_csv(out_path('level_correlations.csv'), index=False)
    print(table.round(3).to_string(index=False))
    for data, column in [(gl, 'life_exp'), (gm, 'child_mortality')]:
        quartiles = quartile_table(data, column)
        quartiles.to_csv(out_path(column + '_by_gdp_quartile.csv'))
        print(quartiles.round(2))
    log_scatter(gl, 'life_exp', 'Life expectancy (years)',
                'GDP (log scale) and life expectancy, 2020',
                'q1_log_gdp_life.png', unit='years')
    log_scatter(gm, 'child_mortality', 'Under-5 deaths per 100 births',
                'GDP and child mortality (log scales), 2020',
                'q2_log_gdp_mortality.png', log_y=True)
    return table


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
    both = panel[panel['Year'] == 2020].dropna()
    delta = dp.changes(panel)
    summarize(gl, ['gdp_pc', 'life_exp'], 'gdp_life_2020')
    summarize(gm, ['gdp_pc', 'child_mortality'], 'gdp_mortality_2020')
    summarize(delta, ['gdp_change_pct', 'life_change', 'mortality_change'],
              'changes')
    delta.to_csv(out_path('changes.csv'), index=False)
    print(validate_changes(delta))
    make_figures(gl, gm, delta)
    analyze_levels(gl, gm, both)


if __name__ == '__main__':
    main()
