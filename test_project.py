"""Felix Qu and Nathan Zhao: tests for data_processing and analysis.

Run `python test_project.py` from the project folder. Every test uses
small, hand-checkable data: tables typed in the test, or the invented
three-country CSVs in test_data/ (never used in the real analysis).
"""
import os
import tempfile

import numpy as np
import pandas as pd

import analysis
import data_processing as dp

TEST_DATA_DIR = 'test_data'


def assert_close(actual, expected):
    """Fail unless two numbers agree to within floating-point error."""
    assert abs(actual - expected) < 1e-6, (actual, expected)


def test_clean():
    """Check years, aggregate removal, and missing values."""
    raw = pd.DataFrame({
        'Entity': ['A', 'A', 'World', 'Unknown', 'B', 'C'],
        'Code': ['AAA', 'AAA', 'OWID_WRL', None, 'BBB', 'CCC'],
        'Year': [1999, 2000, 2000, 2000, 2020, 2021],
        'value': [1, 2, 3, 4, None, 6]})
    result = dp.clean_data(raw, 'value', 'gdp_pc')
    assert list(result['Code']) == ['AAA', 'BBB']
    assert result['gdp_pc'].isna().sum() == 1
    assert result.loc[1, 'gdp_pc'] == 2


def test_clean_rejects_duplicates():
    """Check that a repeated country-year stops the pipeline."""
    raw = pd.DataFrame({
        'Entity': ['A', 'A'], 'Code': ['AAA', 'AAA'],
        'Year': [2000, 2000], 'value': [1, 2]})
    try:
        dp.clean_data(raw, 'value', 'gdp_pc')
        rejected = False
    except AssertionError:
        rejected = True
    assert rejected


def test_join_and_changes():
    """Check country-year matching, missing endpoints and change signs."""
    gdp = pd.DataFrame({
        'Entity': ['A', 'A', 'B', 'C'],
        'Code': ['AAA', 'AAA', 'BBB', 'CCC'],
        'Year': [2000, 2020, 2020, 2000],
        'gdp_pc': [100, 150, 200, 300]})
    health = pd.DataFrame({
        'Code': ['AAA', 'AAA', 'BBB', 'DDD'],
        'Year': [2000, 2020, 2020, 2000],
        'life_exp': [60, 65, 70, 80],
        'child_mortality': [10, 4, 2, 1]})
    joined = dp.join_data(gdp, health, 'life_exp')
    joined = dp.join_data(joined, health, 'child_mortality')
    assert len(joined) == 3
    result = dp.changes(joined)
    assert len(result) == 1
    assert result.loc[0]['gdp_change_pct'] == 50
    assert result.loc[0]['life_change'] == 5
    assert result.loc[0]['mortality_change'] == -6
    assert_close(result.loc[0]['mortality_change_pct'], -60)
    joined.loc[joined['Year'] == 2000, 'life_exp'] = None
    assert len(dp.changes(joined)) == 0


def test_pipeline_on_small_files():
    """Check loading, cleaning and merging on the test_data CSVs.

    By hand: GDP keeps AAA and BBB (2000, 2020) and CCC (2020), dropping
    1999 and World. DDD has no GDP. CCC has no mortality.
    """
    raw = dp.load_raw(TEST_DATA_DIR)
    assert raw['gdp_pc'].shape == (8, 5)
    cleaned = dp.clean_all(raw)
    assert len(cleaned['gdp_pc']) == 5
    assert len(cleaned['life_exp']) == 6
    assert len(cleaned['child_mortality']) == 5
    gdp_life, gdp_mortality, all_three = dp.build_panels(cleaned)
    assert len(gdp_life) == 5
    assert len(gdp_mortality) == 4
    assert len(all_three) == 4
    assert list(all_three.columns) == [
        'Entity', 'Code', 'Year', 'gdp_pc', 'life_exp', 'child_mortality']
    delta = dp.changes(all_three).set_index('Code')
    assert list(delta.index) == ['AAA', 'BBB']
    assert_close(delta.loc['AAA', 'gdp_change_pct'], 100)
    assert_close(delta.loc['AAA', 'life_change'], 6)
    assert_close(delta.loc['BBB', 'mortality_change'], -1)
    assert_close(delta.loc['BBB', 'mortality_change_pct'], -50)


def test_changes_other_endpoint():
    """Check that changes can use a different last year."""
    data = pd.DataFrame({
        'Entity': ['A'] * 3, 'Code': ['AAA'] * 3,
        'Year': [2000, 2019, 2020], 'gdp_pc': [100, 120, 110],
        'life_exp': [60, 64, 62], 'child_mortality': [10, 5, 6]})
    result = dp.changes(data, last=2019)
    assert_close(result.loc[0, 'gdp_change_pct'], 20)
    assert_close(result.loc[0, 'life_change'], 4)
    assert 'gdp_pc_2019' in result.columns


def test_summarize_writes_seven_numbers():
    """Check the saved summary and missing-value files for known data."""
    data = pd.DataFrame({'value': [1, 2, 3, 4, 5],
                         'other': [1, None, 3, None, 5]})
    original = analysis.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as folder:
        analysis.OUTPUT_DIR = folder
        try:
            analysis.summarize(data, ['value'], 'toy')
        finally:
            analysis.OUTPUT_DIR = original
        summary = pd.read_csv(os.path.join(folder, 'toy_summary.csv'),
                              index_col=0)['value']
        missing = pd.read_csv(os.path.join(folder, 'toy_missing.csv'),
                              index_col=0)
    expected = {'count': 5, 'mean': 3, 'std': 2.5 ** 0.5, 'min': 1,
                '25%': 2, '50%': 3, '75%': 4, 'max': 5}
    for name, value in expected.items():
        assert_close(summary[name], value)
    assert missing.loc['value'].iloc[0] == 0
    assert missing.loc['other'].iloc[0] == 2


def test_mean_change_test():
    """Check zero and nonzero mean cases against a hand calculation."""
    values = pd.Series([-2, -1, 1, 2] * 10)
    statistic, pvalue = analysis.mean_change_test(values)
    assert_close(statistic, 0)
    assert_close(pvalue, 1)
    shifted = values + 1
    statistic, pvalue = analysis.mean_change_test(shifted)
    expected = shifted.mean() / (shifted.std() / len(shifted) ** 0.5)
    assert_close(statistic, expected)
    assert 0 < pvalue < 0.05


def test_correlations():
    """Check each coefficient on data where the answer is known.

    y_up rises with x but not in a straight line, so Spearman is exactly 1
    while raw Pearson is below 1. y_log is a straight line in log(x).
    y_power is a straight line only when both are logged.
    """
    x = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    data = pd.DataFrame({'x': x, 'y_up': x ** 3, 'y_down': 100 - x ** 3,
                         'y_log': 5 + 2 * np.log(x), 'y_power': 7 / x})
    result = analysis.correlations(data, 'x', 'y_up')
    assert result['n'] == 6
    assert_close(result['spearman'], 1)
    assert result['pearson_raw'] < 0.99
    assert_close(analysis.correlations(data, 'x', 'y_down', logs=False)
                 ['spearman'], -1)
    assert_close(analysis.correlations(data, 'x', 'y_log')
                 ['pearson_log_x'], 1)
    assert_close(analysis.correlations(data, 'x', 'y_power')
                 ['pearson_log_both'], -1)
    assert 'pearson_log_x' not in analysis.correlations(
        data, 'x', 'y_up', logs=False)


def test_bootstrap_interval():
    """Check repeatability, ordering and a case with a known interval."""
    rng = np.random.default_rng(1)
    x = np.arange(40.0)
    noisy = pd.DataFrame({'x': x, 'y': x + rng.normal(0, 8, 40)})
    first = analysis.bootstrap_interval(noisy, 'x', 'y', replicates=200)
    again = analysis.bootstrap_interval(noisy, 'x', 'y', replicates=200)
    assert first == again
    other = analysis.bootstrap_interval(noisy, 'x', 'y', replicates=200,
                                        seed=7)
    assert first != other
    low, high = first
    estimate = analysis.correlations(noisy, 'x', 'y', logs=False)['spearman']
    assert -1 <= low < estimate < high <= 1
    perfect = pd.DataFrame({'x': x, 'y': 2 * x})
    low, high = analysis.bootstrap_interval(perfect, 'x', 'y',
                                            replicates=50)
    assert_close(low, 1)
    assert_close(high, 1)


def test_association_row():
    """Check that a row combines the label, correlations and interval.

    y is x with each neighboring pair swapped, so every rank differs by 1
    and Spearman = 1 - 6 * 30 / (30 * (30 ** 2 - 1)).
    """
    x = np.arange(1.0, 31.0)
    y = x + np.where(x % 2 == 1, 1, -1)
    data = pd.DataFrame({'x': x, 'y': y})
    row = analysis.association_row('toy', data, 'x', 'y', logs=False)
    assert row['comparison'] == 'toy'
    assert row['n'] == 30
    assert_close(row['spearman'], 1 - 6 * 30 / (30 * 899))
    assert row['spearman_low'] <= row['spearman'] <= row['spearman_high']


def test_quartiles():
    """Check quartile labels and the per-quartile table on eight rows."""
    data = pd.DataFrame({'gdp_pc': [8, 1, 7, 2, 6, 3, 5, 4],
                         'value': [80, 10, 70, 20, 60, 30, 50, 40]})
    labels = list(analysis.gdp_quartiles(data['gdp_pc']))
    lowest, highest = analysis.QUARTILES[0], analysis.QUARTILES[3]
    assert labels[1] == lowest and labels[3] == lowest
    assert labels[0] == highest and labels[2] == highest
    table = analysis.quartile_table(data, 'value')
    assert list(table['countries']) == [2, 2, 2, 2]
    assert list(table['gdp_min']) == [1, 3, 5, 7]
    assert list(table['gdp_max']) == [2, 4, 6, 8]
    assert list(table['mean']) == [15, 35, 55, 75]
    assert list(table['median']) == [15, 35, 55, 75]


def test_trim():
    """Check that trimming drops only the lowest and highest values."""
    data = pd.DataFrame({'value': range(1, 101)})
    result = analysis.trim(data, 'value', share=0.05)
    assert result['value'].min() == 6
    assert result['value'].max() == 95
    assert len(result) == 90


def test_log_trend_and_doubling():
    """Check fitted trends where the effect of doubling GDP is known.

    life gains exactly 3 per doubling. mortality halves per doubling.
    """
    gdp = np.array([1000.0, 2000.0, 4000.0, 8000.0, 16000.0])
    data = pd.DataFrame({'gdp_pc': gdp, 'life': 50 + 3 * np.log2(gdp),
                         'mortality': 8000 / gdp})
    fit, line_x, line_y = analysis.log_trend(data, 'life', log_y=False)
    assert_close(fit.rvalue, 1)
    assert_close(line_x[0], 1000)
    assert_close(line_y[0], data['life'].iloc[0])
    assert analysis.doubling_effect(fit, False, 'years') == (
        '+3.0 years per GDP doubling')
    fit, line_x, line_y = analysis.log_trend(data, 'mortality', log_y=True)
    assert_close(fit.rvalue, -1)
    assert_close(line_y[-1], 0.5)
    assert line_y.min() > 0
    assert analysis.doubling_effect(fit, True, '') == (
        '-50% per GDP doubling')


def test_change_rows():
    """Check that question 3 returns one row per health outcome."""
    growth = np.arange(1.0, 31.0)
    data = pd.DataFrame({
        'gdp_change_pct': growth, 'life_change': growth / 10,
        'mortality_change': -growth / 5,
        'mortality_change_pct': growth - 60})
    rows = analysis.change_rows(data, 'toy')
    assert [row['y'] for row in rows] == list(analysis.OUTCOMES)
    assert_close(rows[0]['spearman'], 1)
    assert_close(rows[1]['spearman'], -1)
    assert_close(rows[2]['spearman'], 1)


def test_anomaly_check():
    """Check with-and-without summaries when one row is extreme."""
    panel = pd.DataFrame({
        'Code': ['AAA', 'BBB', 'CCC'], 'Year': [2009, 2009, 2009],
        'gdp_pc': [10.0, 20.0, 30.0], 'life_exp': [10.0, 70.0, 80.0],
        'child_mortality': [40.0, 2.0, 1.0]})
    original = analysis.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as folder:
        analysis.OUTPUT_DIR = folder
        try:
            result = analysis.anomaly_check(panel, code='AAA', year=2009)
        finally:
            analysis.OUTPUT_DIR = original
    assert result.loc['count', ('with_row', 'life_exp')] == 3
    assert result.loc['count', ('without_row', 'life_exp')] == 2
    assert result.loc['min', ('with_row', 'life_exp')] == 10
    assert result.loc['min', ('without_row', 'life_exp')] == 70
    assert result.loc['max', ('without_row', 'child_mortality')] == 2


def main():
    """Run all independent checks."""
    test_clean()
    test_clean_rejects_duplicates()
    test_join_and_changes()
    test_pipeline_on_small_files()
    test_changes_other_endpoint()
    test_summarize_writes_seven_numbers()
    test_mean_change_test()
    test_correlations()
    test_bootstrap_interval()
    test_association_row()
    test_quartiles()
    test_trim()
    test_log_trend_and_doubling()
    test_change_rows()
    test_anomaly_check()
    print('All tests passed.')


if __name__ == '__main__':
    main()
