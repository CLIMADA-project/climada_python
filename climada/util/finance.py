"""
This file is part of CLIMADA.

Copyright (C) 2017 ETH Zurich, CLIMADA contributors listed in AUTHORS.

CLIMADA is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free
Software Foundation, version 3.

CLIMADA is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with CLIMADA. If not, see <https://www.gnu.org/licenses/>.

---

Finance functionalities.
"""

__all__ = ["NoDataError", "net_present_value", "income_group", "gdp"]

import json
import logging
import shutil
import warnings

import numpy as np
import pandas as pd
import pycountry
import requests
from cartopy.io import shapereader

import climada.util.dataframe_handling as u_pd
from climada.util.constants import SYSTEM_DIR
from climada.util.files_handler import download_file

LOGGER = logging.getLogger(__name__)


class NoDataError(LookupError):
    """Exception raised when requested financial data is unavailable for a country."""


WORLD_BANK_INC_GRP = "https://ddh-openapi.worldbank.org/resources/DR0095334/download"
"""Income group historical data from World bank."""

INCOME_GRP_WB_TABLE = {
    "L": 1,  # low income
    "LM": 2,  # lower middle income
    "UM": 3,  # upper middle income
    "H": 4,  # high income
    "..": np.nan,  # no data
}
"""Meaning of values of world banks' historical table on income groups."""

INCOME_GRP_NE_TABLE = {
    5: 1,  # Low income
    4: 2,  # Lower middle income
    3: 3,  # Upper middle income
    2: 4,  # High income: nonOECD
    1: 4,  # High income: OECD
}
"""Meaning of values of natural earth's income groups."""

FILE_GWP_WEALTH2GDP_FACTORS = "WEALTH2GDP_factors_CRI_2016.csv"
"""File with wealth-to-GDP factors from the
Credit Suisse's Global Wealth Report 2017 (household wealth)"""

WB_URBAN_LAND_MARKUP = 1.24
"""
Markup factor of 24% used by the world bank to include built-value.
See Section 9.2 [Worldbank methodology](https://datacatalog.worldbank.org/search/dataset/0042066/wealth-accounting)
"""


def _nat_earth_shp(resolution="10m", category="cultural", name="admin_0_countries"):
    shp_file = shapereader.natural_earth(
        resolution=resolution, category=category, name=name
    )
    return shapereader.Reader(shp_file)


def net_present_value(years, disc_rates, val_years):
    """Compute net present value.

    Parameters
    ----------
    years : np.array
        array with the sequence of years to consider.
    disc_rates : np.array
        discount rate for every year in years.
    val_years : np.array
        chash flow at each year.

    Returns
    -------
    float
    """
    if years.size != disc_rates.size or years.size != val_years.size:
        raise ValueError(
            f"Wrong input sizes {years.size}, {disc_rates.size}, {val_years.size}."
        )

    npv = val_years[-1]
    for val, disc in zip(val_years[-2::-1], disc_rates[-2::-1]):
        npv = val + npv / (1 + disc)

    return npv


def income_group(cntry_iso, ref_year, shp_file=None):
    """Get country's income group from World Bank's data at a given year,
    or closest year value. If no data, get the natural earth's approximation.

    Parameters
    ----------
    cntry_iso : str
        key = ISO alpha_3 country
    ref_year : int
        reference year
    shp_file : cartopy.io.shapereader.Reader, optional
        shape file with
        INCOME_GRP attribute for every country. Load Natural Earth admin0
        if not provided.

    Returns
    -------
    int, int
        Closest year (0 for Natural Earth) and income group (1 to 4).

    Raises
    ------
    NoDataError
        If no income group data is found in World Bank or Natural Earth.
    """
    try:
        close_year, close_val = world_bank(cntry_iso, ref_year, "INC_GRP")
    except NoDataError:
        # take value from natural earth repository
        close_year, close_val = nat_earth_adm0(
            cntry_iso, "INCOME_GRP", shp_file=shp_file
        )

    LOGGER.info("Income group %s %s: %s.", cntry_iso, close_year, close_val)
    return close_year, close_val


def gdp(cntry_iso, ref_year, shp_file=None, per_capita=False):
    """Get country's (current value) GDP from World Bank's data at a given year, or
    closest year value. If no data, get the natural earth's approximation.

    Parameters
    ----------
    cntry_iso : str
        key = ISO alpha_3 country
    ref_year : int
        reference year
    shp_file : cartopy.io.shapereader.Reader, optional
        shape file with
        GDP_MD attribute for every country. Load Natural Earth admin0
        if not provided.
    per_capita : boolean, optional
        If True, GDP is returned per capita

    Returns
    -------
    int, float
        Closest year and GDP value in current USD.

    Raises
    ------
    NoDataError
        If no GDP data is found in World Bank or Natural Earth.
    ValueError
        If ``cntry_iso`` is rejected as invalid by the World Bank API.
    """
    if cntry_iso == "TWN":
        LOGGER.warning(
            "GDP data for TWN is not provided by World Bank. \
                       Instead, IMF data is returned here."
        )
        close_year, close_val = _gdp_twn(ref_year, per_capita=per_capita)
        return close_year, close_val
    try:
        if per_capita:
            close_year, close_val = world_bank(cntry_iso, ref_year, "NY.GDP.PCAP.CD")
        else:
            close_year, close_val = world_bank(cntry_iso, ref_year, "NY.GDP.MKTP.CD")
    except (NoDataError, requests.exceptions.ConnectionError) as err:
        if isinstance(err, requests.exceptions.ConnectionError):
            warnings.warn(
                "Internet connection failed while retrieving GDPs.",
                UserWarning,
                stacklevel=2,
            )
        close_year, close_val = nat_earth_adm0(
            cntry_iso, "GDP_MD", "GDP_YEAR", shp_file
        )
    LOGGER.info("GDP {} {:d}: {:.3e}.".format(cntry_iso, close_year, close_val))

    return close_year, close_val


def _is_missing_wb_country(country_code: str, indicator: str) -> bool:
    """Return True if a World Bank ``id == '120'`` error is for a valid ISO3
    country lacking World Bank coverage rather than an invalid parameter.
    """
    if (
        not isinstance(country_code, str)
        or not isinstance(indicator, str)
        or not indicator
        or any(char in indicator for char in "/?#")
        or pycountry.countries.get(alpha_3=country_code.upper()) is None
    ):
        return False
    ind_url = f"https://api.worldbank.org/v2/indicators/{indicator}?format=json"
    ind_resp = requests.get(ind_url, timeout=30)
    if ind_resp.status_code != 200:
        return False
    try:
        ind_data = json.loads(ind_resp.text)
    except ValueError:
        return False
    return (
        isinstance(ind_data, list)
        and len(ind_data) > 1
        and isinstance(ind_data[1], list)
        and any(
            isinstance(entry, dict)
            and isinstance(entry.get("id"), str)
            and entry["id"].upper() == indicator.upper()
            for entry in ind_data[1]
        )
    )


def download_world_bank_indicator(
    country_code: str, indicator: str, parse_dates: bool = False
):
    """Download indicator data from the World Bank API for all years or dates on record

    Parameters
    ----------
    country_code : str
        The country code in ISO alpha 3
    indicator : str
        The ID of the indicator in the World Bank API
    parse_dates : bool, optional
        Whether the dates of the indicator data should be parsed as datetime objects.
        If ``False`` (default), this will first try to parse them as ``int`` (this only
        works for yearly data), and then parse as datetime objects if that fails.

    Returns
    -------
    pd.Series
        A series with the values of the indicator for all dates (years) on record

    Raises
    ------
    ValueError
        If the World Bank API rejects ``country_code`` or ``indicator``.
    NoDataError
        If no data is available for a valid ISO alpha-3 country and indicator.
    """
    # Download data from API
    raw_data = []
    pages = np.inf
    page = 1
    while page <= pages:
        url = (
            f"https://api.worldbank.org/v2/countries/{country_code}/indicators/"
            f"{indicator}?format=json&page={page}"
        )
        response = requests.get(url, timeout=30)
        json_data = json.loads(response.text)

        # Check if we received an error message
        try:
            error_id = json_data[0]["message"][0]["id"]
        except (KeyError, IndexError, TypeError):
            error_id = None
        if error_id == "120":
            if _is_missing_wb_country(country_code, indicator):
                raise NoDataError(
                    f"No data available for country {country_code}, "
                    f"indicator {indicator}"
                )
            raise ValueError(
                "Error requesting data from the World Bank API. Did you use the "
                "correct country code and indicator ID?\n"
                f"{url}"
            )

        # Check if there is no data available
        pages = json_data[0]["pages"]
        if pages == 0:
            raise NoDataError(
                f"No data available for country {country_code}, indicator {indicator}"
            )

        # Update the data
        page = page + 1
        raw_data.extend(json_data[1])

    # Create dataframe
    data = pd.DataFrame.from_records(raw_data)

    # Maybe parse dates
    if parse_dates:
        data["date"] = pd.DatetimeIndex(data["date"])
    else:
        try:
            data["date"] = data["date"].astype("int")
        except TypeError:
            data["date"] = pd.DatetimeIndex(data["date"])

    # Only return indicator data (with a proper name)
    return data.set_index("date")["value"].rename(data["indicator"].iloc[0]["value"])


def world_bank(cntry_iso, ref_year, info_ind):
    """Get a World Bank indicator value for a country at the closest available year.

    Parameters
    ----------
    cntry_iso : str
        Country code in ISO 3166-1 alpha-3 format.
    ref_year : int
        Reference year.
    info_ind : str
        World Bank API indicator ID (e.g., ``'NY.GDP.MKTP.CD'``), or
        ``'INC_GRP'`` to read historical income groups from ``OGHIST.xls``.

    Returns
    -------
    int, float or int
        Closest year and indicator value (``int`` for ``'INC_GRP'``, ``float`` otherwise).

    Raises
    ------
    NoDataError
        If the country has no non-missing data for ``info_ind``.
    ValueError
        If ``cntry_iso`` or ``info_ind`` is rejected by the World Bank API.
    requests.exceptions.RequestException, climada.util.files_handler.DownloadException
        If downloading the World Bank data fails.
    """
    if info_ind != "INC_GRP":
        cntry_gdp = download_world_bank_indicator(
            indicator=info_ind, country_code=cntry_iso, parse_dates=False
        )
        years = cntry_gdp.index
        sort_years = np.abs(years - ref_year).argsort()
        close_val = cntry_gdp.iloc[sort_years].dropna()
        if close_val.empty:
            raise NoDataError(
                f"No World Bank indicator '{info_ind}' data available for {cntry_iso}"
            )
        close_year = close_val.index[0]
        close_val = float(close_val.iloc[0])
    else:  # income group level
        fn_ig = SYSTEM_DIR.joinpath("OGHIST.xls")
        dfr_wb = pd.DataFrame()
        if not fn_ig.is_file():
            file_down = download_file(WORLD_BANK_INC_GRP)
            shutil.move(file_down, fn_ig)
        dfr_wb = u_pd.read_excel(fn_ig, "Country Analytical History", skiprows=5)
        dfr_wb = dfr_wb.drop(dfr_wb.index[0:5]).set_index("Unnamed: 0")
        dfr_wb = dfr_wb.replace(
            INCOME_GRP_WB_TABLE.keys(), INCOME_GRP_WB_TABLE.values()
        )

        try:
            cntry_dfr = dfr_wb.loc[cntry_iso]
        except KeyError as err:
            raise NoDataError(
                f"No World Bank indicator '{info_ind}' data available for {cntry_iso}"
            ) from err
        close_val = cntry_dfr.iloc[
            np.abs(np.array(cntry_dfr.index[1:]) - ref_year).argsort() + 1
        ].dropna()
        if close_val.empty:
            raise NoDataError(
                f"No World Bank indicator '{info_ind}' data available for {cntry_iso}"
            )
        close_year = close_val.index[0]
        close_val = int(close_val.iloc[0])

    return close_year, close_val


def nat_earth_adm0(cntry_iso, info_name, year_name=None, shp_file=None):
    """Get country's parameter from Natural Earth's admin0 shape file.

    Parameters
    ----------
    cntry_iso : str
        key = ISO alpha_3 country
    info_name : str
        attribute to get, e.g. 'GDP_MD', 'INCOME_GRP'.
    year_name : str, optional
        year name of the info_name in shape file,
        e.g. 'GDP_YEAR'
    shp_file : cartopy.io.shapereader.Reader, optional
        shape file with
        the requested attribute for every country. Load Natural Earth admin0
        if not provided.

    Returns
    -------
    int, float or int
        Attribute year (0 if ``year_name`` is omitted) and value.

    Raises
    ------
    NoDataError
        If no matching country record or valid attribute value is found.
    """
    if not cntry_iso or cntry_iso == "-99":
        raise NoDataError(f"No {info_name} data for country {cntry_iso} found.")
    if not shp_file:
        shp_file = _nat_earth_shp("10m", "cultural", "admin_0_countries")

    close_val = None
    close_year = 0
    for info in shp_file.records():
        attrs = info.attributes
        if cntry_iso in (
            attrs.get("ADM0_A3"),
            attrs.get("ISO_A3"),
            attrs.get("WB_A3"),
            attrs.get("ADM0_A3_US"),
        ):
            close_val = attrs[info_name]
            close_year = int(attrs[year_name]) if year_name else 0
            break

    # the variable name changed in Natural Earth v5.0.0
    if info_name in ["GDP_MD", "GDP_MD_EST"] and close_val is not None:
        if close_val < 0:
            close_val = None
        else:
            if close_val == 0:
                warnings.warn(
                    f"Natural Earth {info_name} for country {cntry_iso} is 0.",
                    UserWarning,
                    stacklevel=2,
                )
            close_val *= 1e6
    elif info_name == "INCOME_GRP":
        close_val = (
            INCOME_GRP_NE_TABLE.get(int(close_val[0]))
            if isinstance(close_val, str) and close_val[:1].isdigit()
            else None
        )

    if close_val is None:
        raise NoDataError(f"No {info_name} data for country {cntry_iso} found.")

    return close_year, close_val


def wealth2gdp(
    cntry_iso, non_financial=True, ref_year=2016, file_name=FILE_GWP_WEALTH2GDP_FACTORS
):
    """Get country's wealth-to-GDP factor from the
        Credit Suisse's Global Wealth Report 2017 (household wealth).
        Missing value: returns NaN.

    Parameters
    ----------
    cntry_iso : str
        key = ISO alpha_3 country
    non_financial : boolean
        use non-financial wealth (True)
        use total wealth (False)
    ref_year : int
        reference year

    Returns
    -------
    float
    """
    fname = SYSTEM_DIR.joinpath(file_name)
    factors_all_countries = pd.read_csv(
        fname, sep=",", index_col=None, header=0, encoding="ISO-8859-1"
    )
    if ref_year != 2016:
        LOGGER.warning(
            "Reference year for the factor to convert GDP to "
            "wealth was set to 2016 because other years have not "
            "been implemented yet."
        )
        ref_year = 2016
    if non_financial:
        try:
            val = factors_all_countries[
                factors_all_countries["country_iso3"] == cntry_iso
            ]["NFW-to-GDP-ratio"].values[0]
        except (AttributeError, KeyError, IndexError):
            LOGGER.warning("No data for country, using mean factor.")
            val = factors_all_countries["NFW-to-GDP-ratio"].mean()
    else:
        try:
            val = factors_all_countries[
                factors_all_countries["country_iso3"] == cntry_iso
            ]["TW-to-GDP-ratio"].values[0]
        except (AttributeError, KeyError, IndexError):
            LOGGER.warning("No data for country, using mean factor.")
            val = factors_all_countries["TW-to-GDP-ratio"].mean()
    val = np.around(val, 5)
    return ref_year, val


def world_bank_wealth_account(
    cntry_iso, ref_year, variable_name="NW.PCA.TO", no_land=True
):
    """
    Download wealth accounting data from the World Bank API and return the requested
    variable for a country (cntry_iso) and a year (ref_year).
    https://datacatalog.worldbank.org/search/dataset/0042066

    Parameters
    ----------
    cntry_iso : str
        ISO3-code of country, i.e. "CHN" for China
    ref_year : int
        reference year

        * available in data: 1995-2020
        * years within the data range are interpolated
        * for years outside range, indicator is scaled proportionally to GDP

    variable_name : str
        select one variable, i.e.:
        'NW.PCA.TO': Produced capital stock of country
            incl. manufactured or built assets such as machinery,
            equipment, and physical structures
            and value of built-up urban land (24% mark-up)
        'NW.PCA.PC': Produced capital stock per capita
            incl. manufactured or built assets such as machinery,
            equipment, and physical structures
            and value of built-up urban land (24% mark-up)
        'NW.NCA.TO': Total natural capital of country. Natural capital
            includes the valuation of fossil fuel energy (oil, gas,
            hard and soft coal) and minerals (bauxite, copper, gold,
            iron ore, lead, nickel, phosphate, silver, tin, and zinc),
            agricultural land (cropland and pastureland),
            forests (timber and some nontimber forest products), and
            protected areas.
        'NW.TOW.TO': Total wealth of country.
        Note: Values are measured at market exchange rates in
              real chained 2019 US dollars.
              See https://datacatalogfiles.worldbank.org/ddh-published-v2/0042066/9/DR0094582/CWON%202024%20Methodology_10122024.pdf

    no_land : boolean
        If True, return produced capital without built-up land value
        (applies to 'NW.PCA.*' only). The world bank applies a 24% markup
        to include the built-up (or urban) land value, thus this divides
        by a factor 1.24. (See section 9.2 of the worldbank methodology mentioned above).
        Default: True.

    Returns
    -------
    int, float, int
        Year, wealth value in USD, and quality flag (``1`` WB data, ``0`` GDP fallback).

    Raises
    ------
    NoDataError
        If data is missing and cannot be estimated via the ``'NW.PCA.TO'`` fallback.
    ValueError
        If ``cntry_iso`` or ``variable_name`` is rejected by the World Bank API.
    """

    try:
        data_wealth = download_world_bank_indicator(
            country_code=cntry_iso,
            indicator=variable_name,
        ).dropna()
        if data_wealth.empty:
            raise NoDataError(
                f"No World Bank indicator '{variable_name}' data available "
                f"for {cntry_iso}"
            )
    except NoDataError:
        if "NW.PCA.TO" in variable_name:
            warnings.warn(
                "No data available for country. Using non-financial wealth instead",
                UserWarning,
                stacklevel=2,
            )
            gdp_year, gdp_val = gdp(cntry_iso, ref_year)
            fac = wealth2gdp(cntry_iso)[1]
            if np.isnan(fac):
                warnings.warn(
                    f"Missing wealth-to-gdp factor for country {cntry_iso}. "
                    "Using GDP instead.",
                    UserWarning,
                    stacklevel=2,
                )
                fac = 1.0
            return gdp_year, np.around((fac * gdp_val), 1), 0
        raise

    years = data_wealth.index.values
    if ref_year in years:
        result = data_wealth.loc[ref_year]
    elif np.min(years) < ref_year < np.max(years):
        result = np.interp(ref_year, years, data_wealth.values)
    elif ref_year < np.min(years):
        gdp_year, gdp0_val = gdp(cntry_iso, np.min(years))
        gdp_year, gdp_val = gdp(cntry_iso, ref_year)
        result = (
            data_wealth.iloc[data_wealth.index.get_loc(np.min(years))]
            * gdp_val
            / gdp0_val
        )
        ref_year = gdp_year
    else:
        gdp_year, gdp0_val = gdp(cntry_iso, np.max(years))
        gdp_year, gdp_val = gdp(cntry_iso, ref_year)
        result = (
            data_wealth.iloc[data_wealth.index.get_loc(np.max(years))]
            * gdp_val
            / gdp0_val
        )
        ref_year = gdp_year

    if "NW.PCA." in variable_name and no_land:
        result = result / WB_URBAN_LAND_MARKUP
    return ref_year, np.around(result, 1), 1


def _gdp_twn(ref_year, per_capita=False):
    """returns GDP for TWN (Republic of China / Taiwan Province of China) based
    on a CSV sheet downloaded from the
    International Monetary Fund (IMF).
    The reason for this special treatment is the
    lack of GDP data for TWN in the World Bank data

    Data Source:
        https://www.imf.org/external/pubs/ft/weo/2019/02/weodata/index.aspx
        https://www.imf.org/external/pubs/ft/weo/2019/02/weodata/weorept.aspx?sy=1980&ey=2024&scsm=1&ssd=1&sic=1&sort=country&ds=.&br=1&pr1.x=42&pr1.y=10&c=528&s=NGDPD%2CNGDP_D%2CNGDPDPC&grp=0&a=
        (saved as CSV with name GDP_TWN_IMF_WEO_data in SYSTEM_DIR)

    Parameters
    ----------
    ref_year : int
        reference year, i.e. the year for which a GDP value is required
    per_capita : boolean
        return GDP per capita? Default False.

    Returns
    -------
    float
    """
    fname = "GDP_TWN_IMF_WEO_data.csv"
    if not SYSTEM_DIR.joinpath(fname).is_file():
        raise FileNotFoundError(f"File {fname} not found in SYSTEM_DIR")
    if per_capita:
        var_name = "Gross domestic product per capita, current prices"
    else:
        var_name = "Gross domestic product, current prices"
    if ref_year < 1980:
        close_year = 1980
    elif ref_year > 2024:
        close_year = 2024
    else:
        close_year = ref_year
    data = pd.read_csv(
        SYSTEM_DIR.joinpath("GDP_TWN_IMF_WEO_data.csv"), index_col=None, header=0
    )
    close_val = data.loc[
        data["Subject Descriptor"] == var_name, str(close_year)
    ].values[0]
    close_val = float(close_val.replace(",", ""))
    if not per_capita:
        close_val = close_val * 1e9
    return close_year, close_val
