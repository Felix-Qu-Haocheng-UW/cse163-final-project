"""Felix Qu and Nathan Zhao: load, clean and merge the OWID datasets.

Each function returns a new DataFrame. Nothing is imputed or edited by hand.
"""
import os

import pandas as pd

# file name -> (indicator column in the raw CSV, short name used in our code)
SOURCES = {
    'gdp-per-capita-worldbank.csv': ('GDP per capita', 'gdp_pc'),
    'life-expectancy.csv': ('Life expectancy', 'life_exp'),
    'child-mortality.csv': ('Under-five mortality rate (selected)',
                            'child_mortality'),
}
FIRST_YEAR = 2000
LAST_YEAR = 2020


def clean_data(data, indicator, name):
    """Return unique country/territory rows for 2000-2020.

    Keep three-letter codes. Fail on duplicate country-years rather than
    silently choosing one conflicting observation. Do not impute values.
    """
    country_code = data['Code'].str.len() == 3
    in_period = (data['Year'] >= FIRST_YEAR) & (data['Year'] <= LAST_YEAR)
    result = data[country_code & in_period]
    result = result[['Entity', 'Code', 'Year', indicator]].copy()
    result.columns = ['Entity', 'Code', 'Year', name]
    counts = result.groupby(['Code', 'Year']).size()
    assert counts.max() <= 1
    return result


def load_raw(data_dir):
    """Return a dict of short name -> raw DataFrame read from data_dir."""
    raw = {}
    for filename, (_, name) in SOURCES.items():
        raw[name] = pd.read_csv(os.path.join(data_dir, filename))
    return raw


def clean_all(raw):
    """Return a dict of short name -> cleaned DataFrame.

    The indicator column is selected by its name in SOURCES. GDP must be
    positive so that ratios and logs are defined.
    """
    cleaned = {}
    for indicator, name in SOURCES.values():
        cleaned[name] = clean_data(raw[name], indicator, name)
    gdp = cleaned['gdp_pc']
    cleaned['gdp_pc'] = gdp[gdp['gdp_pc'] > 0]
    return cleaned


def join_data(left, right, name):
    """Inner-join a second indicator using country code and year."""
    return left.merge(right[['Code', 'Year', name]], on=['Code', 'Year'])


def build_panels(cleaned):
    """Return the GDP-life, GDP-mortality and three-indicator panels."""
    gdp = cleaned['gdp_pc']
    gdp_life = join_data(gdp, cleaned['life_exp'], 'life_exp')
    gdp_mortality = join_data(gdp, cleaned['child_mortality'],
                              'child_mortality')
    all_three = join_data(gdp_life, cleaned['child_mortality'],
                          'child_mortality')
    return gdp_life, gdp_mortality, all_three


def changes(data, first=FIRST_YEAR, last=LAST_YEAR):
    """Return complete first/last country pairs and endpoint differences.

    Column suffixes are always _2000 and _2020 style: _<first> and _<last>.
    Health changes are last minus first. mortality_change is in deaths per
    100 births (points); mortality_change_pct is relative to the first year.
    """
    start = data[data['Year'] == first]
    end = data[data['Year'] == last]
    first, last = str(first), str(last)
    result = start.merge(end, on='Code', suffixes=('_' + first, '_' + last))
    result = result.dropna()
    result['gdp_change_pct'] = 100 * (
        result['gdp_pc_' + last] / result['gdp_pc_' + first] - 1)
    result['life_change'] = (
        result['life_exp_' + last] - result['life_exp_' + first])
    result['mortality_change'] = (
        result['child_mortality_' + last]
        - result['child_mortality_' + first])
    result['mortality_change_pct'] = 100 * (
        result['child_mortality_' + last]
        / result['child_mortality_' + first] - 1)
    return result
