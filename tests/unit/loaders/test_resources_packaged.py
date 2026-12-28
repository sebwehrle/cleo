"""
loaders: packaged resources tests.
Split from merged test_resources_and_safe_extract.py
"""

from importlib import resources as importlib_resources

import numpy as np
import pytest
import yaml


EXPECTED = {
    "clc_codes.yml",
    "cost_assumptions.yml",
    "Enercon.E101.3050.yml",
    "Enercon.E126.3500.yml",
    "Enercon.E115.3000.yml",
    "Enercon.E138.3500.yml",
    "Enercon.E160.5560.yml",
    "Enercon.E40.500.yml",
    "Enercon.E82.3000.yml",
    "Vestas.V100.1800.yml",
    "Vestas.V100.2000.yml",
    "Vestas.V112.3075.yml",
    "Vestas.V136.4200.yml",
    "Vestas.V150.4200.yml",
    "Vestas.V162.5600.yml",
    "Vestas.V162.7200.yml",
}


def test_packaged_resources_present():
    root = importlib_resources.files("cleo").joinpath("resources")
    assert root.is_dir(), "Expected package directory cleo/resources/ to exist"

    found = {p.name for p in root.iterdir() if p.is_file() and p.name.endswith(".yml")}
    missing = EXPECTED - found
    assert not missing, f"Missing packaged YAML resources: {sorted(missing)}"


def _turbine(name):
    text = importlib_resources.files("cleo").joinpath("resources", name).read_text(encoding="utf-8")
    return yaml.safe_load(text)


TURBINES = sorted(EXPECTED - {"clc_codes.yml", "cost_assumptions.yml"})


@pytest.mark.parametrize("name", TURBINES)
def test_power_coefficient_is_physically_possible(name):
    """No turbine extracts more than 16/27 of the power in the wind (Betz limit).

    A curve entered for the wrong rotor diameter or rated power exceeds it easily. Speeds below 3 m/s are left out: there
    the output is a few kW, and rounding dominates the coefficient.
    """
    turbine = _turbine(name)
    speed, share = np.array(turbine["V"], dtype=float), np.array(turbine["cf"], dtype=float)
    assert speed.shape == share.shape
    in_wind = 0.5 * 1.225 * np.pi * (turbine["rotor_diameter"] / 2) ** 2 * speed**3  # W
    coefficient = share * turbine["capacity"] * 1000 / in_wind
    assert coefficient[speed >= 3].max() < 16 / 27


def test_e101_follows_the_data_sheet():
    """Power in kW at whole wind speeds, Enercon data sheet D0390053-4, table 2."""
    turbine = _turbine("Enercon.E101.3050.yml")
    sheet = {3: 37, 5: 258, 7: 790, 8: 1200, 10: 2340, 12: 3034, 13: 3050, 25: 3050}
    power = np.interp(list(sheet), turbine["V"], turbine["cf"]) * turbine["capacity"]
    np.testing.assert_allclose(power, list(sheet.values()), atol=1)
