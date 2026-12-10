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

This modules implements the CalcRiskMetrics classes.

CalcRiskMetrics are used to compute risk metrics (and intermediate requirements)
in between two snapshots.

As these computations are not always required and can become "heavy", a so called "lazy"
approach is used: computation is only done when required, and then stored.

"""

from __future__ import annotations

import datetime
import itertools
import logging
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from climada.engine.impact import Impact, ImpactFreqCurve
from climada.engine.impact_calc import ImpactCalc

if TYPE_CHECKING:
    from climada.entity.measures import Measure
    from climada.entity.measures.types import KwargsSpec

from climada.entity.measures.types import MeasureKwargs
from climada.trajectories.constants import (
    AAI_METRIC_NAME,
    CONTRIBUTION_BASE_RISK_NAME,
    CONTRIBUTION_EXPOSURE_NAME,
    CONTRIBUTION_HAZARD_NAME,
    CONTRIBUTION_INTERACTION_TERM_NAME,
    CONTRIBUTION_TOTAL_RISK_NAME,
    CONTRIBUTION_VULNERABILITY_NAME,
    COORD_ID_COL_NAME,
    DATE_COL_NAME,
    DEFAULT_PERIOD_INDEX_NAME,
    EAI_METRIC_NAME,
    GROUP_COL_NAME,
    GROUP_ID_COL_NAME,
    MEASURE_COL_NAME,
    METRIC_COL_NAME,
    NO_MEASURE_VALUE,
    RISK_COL_NAME,
    RP_VALUE_PREFIX,
    SNAP_ID_NAME,
    UNIT_COL_NAME,
)
from climada.trajectories.impact_calc_strat import ImpactComputationStrategy
from climada.trajectories.interpolation import (
    ImpactInterpolationStrategy,
    linear_convex_combination,
)
from climada.trajectories.snapshot import Snapshot
from climada.util.config import CONFIG

LOGGER = logging.getLogger(__name__)

__all__ = [
    "CalcRiskMetricsPeriod",
    "CalcRiskMetricsPoints",
    "calc_freq_curve",
    "calc_per_date_aais",
    "calc_per_date_eais",
    "calc_per_date_rps",
]


def lazy_property(method):
    """
    Decorator that converts a method into a cached, lazy-evaluated property.

    This decorator is intended for properties that require heavy computation.
    The result is calculated only when first accessed and then stored in a
    corresponding private attribute (e.g., a method named `impact` will
    cache its result in `_impact`).

    Parameters
    ----------
    method : callable
        The method to be converted into a lazy property.

    Returns
    -------
    property
        A property object that handles the caching logic and attribute access.

    Notes
    -----
    The caching behavior can be globally toggled via the
    `_CACHE_SETTINGS["ENABLE_LAZY_CACHE"]` flag. If disabled, the
    method will be re-evaluated on every access.

    """
    attr_name = f"_{method.__name__}"

    @property
    def _lazy(self):
        if not CONFIG.trajectory_caching.bool():
            return method(self)

        if getattr(self, attr_name) is None:
            setattr(self, attr_name, method(self))

        return getattr(self, attr_name)

    return _lazy


def resolve_kwargs(spec: KwargsSpec | None, snapshot) -> dict[str, Any]:
    """Return the kwargs to apply a measure to `snapshot`.

    Parameters
    ----------
    spec : MeasureKwargs or callable, optional
        Static kwargs, or a function ``snapshot -> MeasureKwargs``.
    snapshot : Snapshot
        The snapshot the measure is applied to.

    Returns
    -------
    MeasureKwargs

    Raises
    ------
    TypeError
        If `spec` (or the provider's return value) is not a `MeasureKwargs`.
    """
    if spec is None:
        return {}
    resolved = spec(snapshot) if callable(spec) else spec
    if not isinstance(resolved, MeasureKwargs):
        raise TypeError(f"Expected MeasureKwargs, got {type(resolved).__name__}")
    return resolved.to_apply_kwargs()


class CalcRiskMetricsPoints:
    """This class handles the computation of impacts for a list of `Snapshot`.

    Note that most attribute like members are properties with their own docstring.

    Attributes
    ----------

    impact_computation_strategy: ImpactComputationStrategy, optional
        The method used to calculate the impact from the (Haz,Exp,Vul) of the snapshots.
        Defaults to ImpactCalc
    measure: Measure, optional
        The measure applied to snapshots. Defaults to None.

    Notes
    -----

    This class is intended for internal computation.
    """

    def __init__(
        self,
        snapshots: list[Snapshot],
        impact_computation_strategy: ImpactComputationStrategy,
    ) -> None:
        """Initialize a new `CalcRiskMetricsPoints`

        This initializes and instantiate a new `CalcRiskMetricsPoints` object.
        No computation is done at initialisation and only done "just in time".

        Parameters
        ----------
        snapshots : List[Snapshot]
            The `Snapshot` list to compute risk for.
        impact_computation_strategy: ImpactComputationStrategy, optional
            The method used to calculate the impact from the (Haz,Exp,Vul) of the two snapshots.
            Defaults to ImpactCalc

        """

        self._init_impact_data()
        self._snapshots = snapshots
        self.impact_computation_strategy = impact_computation_strategy
        self._snap_idx = self._build_indexes()
        try:
            self._group_id = np.unique(
                np.concatenate(
                    [
                        snap.exposure.gdf[GROUP_ID_COL_NAME]
                        for snap in self.snapshots
                        if GROUP_ID_COL_NAME in snap.exposure.gdf.columns
                    ]
                )
            )
        except ValueError as exc:
            error_message = str(exc).lower()
            if "need at least one array to concatenate" in error_message:
                self._group_id = np.array([])
            else:
                raise

    @property
    def snapshots(self):
        return self._snapshots

    def _build_indexes(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays(
            [
                pd.RangeIndex(len(self.snapshots)),
                pd.DatetimeIndex(
                    [snap.date for snap in self.snapshots],
                ),
                [
                    snap.measure.name if snap.measure else NO_MEASURE_VALUE
                    for snap in self.snapshots
                ],
            ],
            names=[SNAP_ID_NAME, DATE_COL_NAME, MEASURE_COL_NAME],
        )

    def _init_impact_data(self):
        """Util method that resets computed data, for instance when
        changing the computation strategy.

        """
        self._impacts = None
        self._eai_gdf = None
        self._per_date_eai = None
        self._per_date_aai = None

    _reset_impact_data = _init_impact_data

    @property
    def impact_computation_strategy(self) -> ImpactComputationStrategy:
        """The method used to calculate the impact from the (Haz,Exp,Vul)
        of the snapshots.

        """
        return self._impact_computation_strategy

    @impact_computation_strategy.setter
    def impact_computation_strategy(self, value, /):
        if not isinstance(value, ImpactComputationStrategy):
            raise TypeError(
                "The provided value is not an ImpactComputationStrategy object. "
                "See the trajectory module documentation for more information on "
                "how to define your own impact computation strategies."
            )

        self._impact_computation_strategy = value
        self._reset_impact_data()

    @lazy_property
    def impacts(self) -> list[Impact]:
        """Return Impact object for the different snapshots."""

        return [
            self.impact_computation_strategy.compute_impacts(
                snap.exposure, snap.hazard, snap.impfset
            )
            for snap in self.snapshots
        ]

    @lazy_property
    def per_date_eai(self) -> np.ndarray:
        """Expected annual impacts per snapshot."""

        return np.array([imp.eai_exp for imp in self.impacts])

    @lazy_property
    def per_date_aai(self) -> np.ndarray:
        """Average annual impacts per snapshot."""

        return np.array([imp.aai_agg for imp in self.impacts])

    def calc_eai_gdf(self) -> pd.DataFrame:
        """Convenience function returning a DataFrame
        from `per_date_eai`.

        This can easily be merged with the GeoDataFrame of
        the exposure object of one of the `Snapshot`.

        Notes
        -----

        The DataFrame from the first snapshot of the list is used
        as a basis (notably for `value` and `group_id`).

        """

        metric_df = pd.DataFrame(
            self.per_date_eai,
            index=self._snap_idx,
            columns=self.snapshots[0].exposure.gdf.index,
        )

        metric_df = metric_df.reset_index().melt(
            id_vars=list(self._snap_idx.names),
            var_name=COORD_ID_COL_NAME,
            value_name=RISK_COL_NAME,
        )
        eai_gdf = pd.concat(
            [
                snap.exposure.gdf.reset_index(names=[COORD_ID_COL_NAME]).assign(
                    **{SNAP_ID_NAME: i, DATE_COL_NAME: snap.date},
                )
                for i, snap in enumerate(self.snapshots)
            ]
        )
        if GROUP_ID_COL_NAME in eai_gdf.columns:
            eai_gdf = eai_gdf[[SNAP_ID_NAME, COORD_ID_COL_NAME, GROUP_ID_COL_NAME]]
        else:
            eai_gdf[[GROUP_ID_COL_NAME]] = pd.NA
            eai_gdf = eai_gdf[[SNAP_ID_NAME, COORD_ID_COL_NAME, GROUP_ID_COL_NAME]]

        eai_gdf = eai_gdf.merge(metric_df, on=[SNAP_ID_NAME, COORD_ID_COL_NAME])
        eai_gdf = eai_gdf.rename(columns={GROUP_ID_COL_NAME: GROUP_COL_NAME})
        eai_gdf[GROUP_COL_NAME] = pd.Categorical(
            eai_gdf[GROUP_COL_NAME], categories=self._group_id
        )
        eai_gdf[METRIC_COL_NAME] = EAI_METRIC_NAME
        eai_gdf[UNIT_COL_NAME] = self.snapshots[0].exposure.value_unit
        return eai_gdf

    def calc_aai_metric(self) -> pd.DataFrame:
        """Compute a DataFrame of the AAI for each snapshot."""

        aai_df = pd.DataFrame(
            index=self._snap_idx, columns=[RISK_COL_NAME], data=self.per_date_aai
        )
        aai_df[GROUP_COL_NAME] = pd.Categorical(
            [pd.NA] * len(aai_df), categories=self._group_id
        )
        aai_df[METRIC_COL_NAME] = AAI_METRIC_NAME
        aai_df[UNIT_COL_NAME] = self.snapshots[0].exposure.value_unit
        aai_df.reset_index(inplace=True)
        return aai_df

    def calc_aai_per_group_metric(self) -> pd.DataFrame | None:
        """Compute a DataFrame of the AAI distinguised per group id
        in the exposures, for each snapshot.

        """

        if len(self._group_id) < 1:
            LOGGER.warning(
                "No group id defined in the Exposures object. Per group aai will be empty."
            )
            return None

        eai_pres_groups = self.calc_eai_gdf()[
            [
                SNAP_ID_NAME,
                MEASURE_COL_NAME,
                DATE_COL_NAME,
                COORD_ID_COL_NAME,
                GROUP_COL_NAME,
                RISK_COL_NAME,
            ]
        ].copy()
        aai_per_group_df = eai_pres_groups.groupby(
            [SNAP_ID_NAME, MEASURE_COL_NAME, DATE_COL_NAME, GROUP_COL_NAME],
            as_index=False,
            observed=True,
        ).agg({RISK_COL_NAME: "sum"})
        aai_per_group_df[METRIC_COL_NAME] = AAI_METRIC_NAME
        aai_per_group_df[UNIT_COL_NAME] = self.snapshots[0].exposure.value_unit
        return aai_per_group_df

    def calc_return_periods_metric(self, return_periods: list[int]) -> pd.DataFrame:
        """Compute a DataFrame of the estimated impacts for a list
        of return periods, for each snapshot.

        Parameters
        ----------

        return_periods : list of int
            The return periods to estimate impacts for.
        """

        per_date_rp = np.array(
            [
                imp.calc_freq_curve(return_per=return_periods).impact
                for imp in self.impacts
            ]
        )
        rp_df = pd.DataFrame(
            index=self._snap_idx, columns=return_periods, data=per_date_rp
        ).melt(value_name=RISK_COL_NAME, var_name="rp", ignore_index=False)
        rp_df.reset_index(inplace=True)
        rp_df[GROUP_COL_NAME] = pd.Categorical(
            [pd.NA] * len(rp_df), categories=self._group_id
        )
        rp_df[METRIC_COL_NAME] = RP_VALUE_PREFIX + "_" + rp_df["rp"].astype(str)
        rp_df = rp_df.drop("rp", axis=1)
        rp_df[UNIT_COL_NAME] = self.snapshots[0].exposure.value_unit
        return rp_df

    def _apply_measure(
        self,
        measure: Measure,
        enforce_copy: bool = True,
        kwargs_spec: KwargsSpec | None = None,
    ) -> CalcRiskMetricsPoints:
        """Creates a new `CalcRiskMetricsPoints` object by applying the effects
        of the given measure.

        The effects of the measure are applied to all the snapshots contained
        in the initial `CalcRiskMetricsPoints` and a new `CalcRiskMetricsPoints`
        containing the modified snapshots is returned.

        Parameters
        ----------
        measure : Measure
            The measure to apply.

        Returns
        -------

        CalcRiskMetricsPoints
            The risk period with given measure applied.

        """
        snapshots_meas = [
            snap.apply_measure(
                measure=measure,
                enforce_copy=enforce_copy,
                **resolve_kwargs(kwargs_spec, snap),
            )
            for snap in self.snapshots
        ]
        risk_period = CalcRiskMetricsPoints(
            self.snapshots + snapshots_meas,
            self.impact_computation_strategy,
        )
        return risk_period


class CalcRiskMetricsPeriod:
    """This class handles the computation of impacts for a risk period.

    This object handles the interpolations and computations of risk metrics in
    between two given snapshots, along a DateTimeIndex build from either a
    `time_resolution` (which must be a valid "freq" string to build a DateTimeIndex)
    and defaults to "Y" (start of the year) or `time_points` integer argument, in which case
    the DateTimeIndex will have that many periods.

    Note that most attribute like members are properties with their own docstring.

    Attributes
    ----------

    date_idx: pd.PeriodIndex
        The date index for the different interpolated points between the two snapshots
    interpolation_strategy: InterpolationStrategy, optional
        The approach used to interpolate impact matrices in between the two snapshots,
        linear by default.
    impact_computation_strategy: ImpactComputationStrategy, optional
        The method used to calculate the impact from the (Haz,Exp,Vul) of the two snapshots.
        Defaults to ImpactCalc
    measure: Measure, optional
        The measure to apply to both snapshots. Defaults to None.

    Notes
    -----

    This class is intended for internal computation.
    """

    def __init__(
        self,
        snapshot_start: Snapshot,
        snapshot_end: Snapshot,
        *,
        time_resolution: str,
        interpolation_strategy: ImpactInterpolationStrategy,
        impact_computation_strategy: ImpactComputationStrategy,
    ):
        """Initialize a new `CalcRiskMetricsPeriod`

        This initializes and instantiate a new `CalcRiskMetricsPeriod` object.
        No computation is done at initialisation and only done "just in time".

        Parameters
        ----------
        snapshot_start : Snapshot
            The `Snapshot` at the start of the risk period.
        snapshot_end : Snapshot
            The `Snapshot` at the end of the risk period.
        time_resolution : str, optional
            One of pandas date offset strings or corresponding objects.
            See :func:`pandas.period_range`.
        time_points : int, optional
            Number of periods to generate for the PeriodIndex.
        interpolation_strategy: InterpolationStrategy, optional
            The approach used to interpolate impact matrices in
            between the two snapshots, linear by default.
        impact_computation_strategy: ImpactComputationStrategy, optional
            The method used to calculate the impact from the (Haz,Exp,Vul)
            of the two snapshots.
            Defaults to ImpactCalc

        """

        LOGGER.debug("Instantiating new CalcRiskPeriod.")
        self._snapshot_start = snapshot_start
        self._snapshot_end = snapshot_end
        self.date_idx = self._set_date_idx(
            date1=snapshot_start.date,
            date2=snapshot_end.date,
            freq=time_resolution,
            name=DEFAULT_PERIOD_INDEX_NAME,
        )
        self.interpolation_strategy = interpolation_strategy
        self.impact_computation_strategy = impact_computation_strategy
        self.measure = None  # Only possible to set with apply_measure()

        self._group_id_E0 = (
            np.array(self.snapshot_start.exposure.gdf[GROUP_ID_COL_NAME].values)
            if GROUP_ID_COL_NAME in self.snapshot_start.exposure.gdf.columns
            else np.array([])
        )
        self._group_id_E1 = (
            np.array(self.snapshot_end.exposure.gdf[GROUP_ID_COL_NAME].values)
            if GROUP_ID_COL_NAME in self.snapshot_end.exposure.gdf.columns
            else np.array([])
        )
        self._groups_id = np.unique(
            np.concatenate([self._group_id_E0, self._group_id_E1])
        )

    def _reset_impact_data(self):
        """Util method that resets computed data, for instance when changing the time resolution."""
        for fut in list(itertools.product([0, 1], repeat=3)):
            setattr(self, f"_E{fut[0]}H{fut[1]}V{fut[2]}", None)

        self._per_date_eai = None
        self._per_date_aai = None

    @staticmethod
    def _set_date_idx(
        date1: str | pd.Timestamp | datetime.date,
        date2: str | pd.Timestamp | datetime.date,
        freq: str | None = None,
        name: str | None = None,
    ) -> pd.PeriodIndex:
        """Generate a date range index based on the provided parameters.

        Parameters
        ----------
        date1 : str or pd.Timestamp or datetime.date
            The start date of the period range.
        date2 : str or pd.Timestamp or datetime.date
            The end date of the period range.
        freq : str, optional
            Frequency string for the period range.
            See `here <https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#period-aliases>`_.
        name : str, optional
            Name of the resulting period range index.

        Returns
        -------
        pd.PeriodIndex
            A PeriodIndex representing the date range.

        Raises
        ------
        ValueError
            If the number of periods and frequency given to period_range are inconsistent.
        """
        ret = pd.period_range(
            date1,
            date2,
            freq=freq,
            name=name,
        )
        return ret

    @property
    def snapshot_start(self) -> Snapshot:
        """The `Snapshot` at the start of the risk period."""
        return self._snapshot_start

    @property
    def snapshot_end(self) -> Snapshot:
        """The `Snapshot` at the end of the risk period."""
        return self._snapshot_end

    @property
    def date_idx(self) -> pd.PeriodIndex:
        """The pandas PeriodIndex representing the time dimension of the risk period."""
        return self._date_idx

    @date_idx.setter
    def date_idx(self, value, /):
        if not isinstance(value, pd.PeriodIndex):
            raise TypeError("Not a PeriodIndex")

        self._date_idx = value  # Avoids weird hourly data
        self._time_resolution = self.date_idx.freq
        self._reset_impact_data()

    @property
    def time_points(self) -> int:
        """The numbers of different time points (periods) in the risk period."""
        return len(self.date_idx)

    @property
    def time_resolution(self) -> str:
        """The time resolution of the risk periods, expressed as
        a pandas period frequency string.

        """
        return self._time_resolution  # type: ignore

    @time_resolution.setter
    def time_resolution(self, value, /):
        self.date_idx = pd.period_range(
            self.snapshot_start.date,
            self.snapshot_end.date,
            freq=value,
            name=DEFAULT_PERIOD_INDEX_NAME,
        )

    @property
    def interpolation_strategy(self) -> ImpactInterpolationStrategy:
        """The approach used to interpolate impact matrices in between the two snapshots."""
        return self._interpolation_strategy

    @interpolation_strategy.setter
    def interpolation_strategy(self, value, /):
        if not isinstance(value, ImpactInterpolationStrategy):
            raise TypeError("Not an interpolation strategy")

        self._interpolation_strategy = value
        self._reset_impact_data()

    @property
    def impact_computation_strategy(self) -> ImpactComputationStrategy:
        """The method used to calculate the impact from the (Haz,Exp,Vul) of the two snapshots."""
        return self._impact_computation_strategy

    @impact_computation_strategy.setter
    def impact_computation_strategy(self, value, /):
        if not isinstance(value, ImpactComputationStrategy):
            raise TypeError("Not an impact computation strategy")

        self._impact_computation_strategy = value
        self._reset_impact_data()

    def apply_measure(self, measure: Measure) -> CalcRiskMetricsPeriod:
        """Creates a new `CalcRiskMetricsPeriod` object with a measure.

        The given measure is applied to both snapshot of the risk period.

        Parameters
        ----------
        measure : Measure
            The measure to apply.

        Returns
        -------

        CalcRiskPeriod
            The risk period with given measure applied.

        """
        snap0 = self.snapshot_start.apply_measure(measure)
        snap1 = self.snapshot_end.apply_measure(measure)

        risk_period = CalcRiskMetricsPeriod(
            snap0,
            snap1,
            time_resolution=self.time_resolution,
            interpolation_strategy=self.interpolation_strategy,
            impact_computation_strategy=self.impact_computation_strategy,
        )

        risk_period.measure = measure
        return risk_period

    ###################################################
    ##### Impact objects cube / Risk Cube corners #####

    @lazy_property
    def E0H0V0(self) -> Impact:
        """Impact object corresponding to starting exposure,
        starting hazard and starting vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_start.exposure,
            self.snapshot_start.hazard,
            self.snapshot_start.impfset,
        )

    @lazy_property
    def E1H0V0(self) -> Impact:
        """Impact object corresponding to future exposure,
        starting hazard and starting vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_end.exposure,
            self.snapshot_start.hazard,
            self.snapshot_start.impfset,
        )

    @lazy_property
    def E0H1V0(self) -> Impact:
        """Impact object corresponding to starting exposure,
        future hazard and starting vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_start.exposure,
            self.snapshot_end.hazard,
            self.snapshot_start.impfset,
        )

    @lazy_property
    def E1H1V0(self) -> Impact:
        """Impact object corresponding to future exposure,
        future hazard and starting vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_end.exposure,
            self.snapshot_end.hazard,
            self.snapshot_start.impfset,
        )

    @lazy_property
    def E0H0V1(self) -> Impact:
        """Impact object corresponding to starting exposure,
        starting hazard and future vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_start.exposure,
            self.snapshot_start.hazard,
            self.snapshot_end.impfset,
        )

    @lazy_property
    def E1H0V1(self) -> Impact:
        """Impact object corresponding to future exposure,
        starting hazard and future vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_end.exposure,
            self.snapshot_start.hazard,
            self.snapshot_end.impfset,
        )

    @lazy_property
    def E0H1V1(self) -> Impact:
        """Impact object corresponding to starting exposure,
        future hazard and future vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_start.exposure,
            self.snapshot_end.hazard,
            self.snapshot_end.impfset,
        )

    @lazy_property
    def E1H1V1(self) -> Impact:
        """Impact object corresponding to future exposure,
        future hazard and future vulnerability.

        """
        return self.impact_computation_strategy.compute_impacts(
            self.snapshot_end.exposure,
            self.snapshot_end.hazard,
            self.snapshot_end.impfset,
        )

    ###############################

    #################################################
    ### Impact Matrices arrays / Risk Cube edges ####

    def _interp_mats(self, start_attr, end_attr) -> list:
        """Helper to reduce repetition in impact matrix interpolation."""
        start = getattr(self, start_attr).imp_mat
        end = getattr(self, end_attr).imp_mat
        return self.interpolation_strategy.interp_over_exposure_dim(
            start, end, self.time_points
        )

    def _imp_mats(self, invariant: str) -> list:
        """List of `time_points` impact matrices with changing
        exposure, and invariant hazard and vulnerability.

        """
        if re.match(r"H[01]V[01]", invariant):
            return self._interp_mats(f"E0{invariant}", f"E1{invariant}")

        if re.match(r"E[01]H[01]V[01]", invariant):
            return [
                getattr(self, invariant).imp_mat.copy() for _ in range(self.time_points)
            ]

        raise ValueError(
            f"Unrecognised invariant format ({invariant}), should be H[01]V[01] | E[01]H[01]V[01]"
        )

    ###############################

    ###############################
    ########## Core EAI ###########

    def _per_date_eais_interp(self, invariant: str) -> np.ndarray:
        """Expected annual impacts for changing exposure, and fixed
        hazard and vulnerability.

        """
        return calc_per_date_eais(
            self._imp_mats(invariant=invariant),
            (
                self.snapshot_start.hazard.frequency
                if "H0" in invariant
                else self.snapshot_end.hazard.frequency
            ),
        )

    ##############################
    ######### Core AAIs ##########

    # Not required for final AAIs computation (we use final EAIs instead),
    # but could be useful in the future?

    def _per_date_aais_interp(self, invariant: str) -> np.ndarray:
        """Average periodic impacts for specified invariant."""
        return calc_per_date_aais(self._per_date_eais_interp(invariant=invariant))

    #############################
    ######### Core RPs  #########

    def _per_date_return_periods(
        self, invariant: str, return_periods: list[int]
    ) -> np.ndarray:
        return calc_per_date_rps(
            self._imp_mats(invariant=invariant),
            (
                self.snapshot_start.hazard.frequency
                if "H0" in invariant
                else self.snapshot_end.hazard.frequency
            ),
            str(self.date_idx.freq.n),
            return_periods,
        )

    ##################################
    ##### Interpolation of metrics ###

    # Actual results

    def _calc_eai(self) -> np.ndarray:
        """Compute the EAIs at each date of the risk period
        (including changes in exposure, hazard and vulnerability).

        """

        per_date_eai_H0V0, per_date_eai_H1V0, per_date_eai_H0V1, per_date_eai_H1V1 = (
            self._per_date_eais_interp("H0V0"),
            self._per_date_eais_interp("H1V0"),
            self._per_date_eais_interp("H0V1"),
            self._per_date_eais_interp("H1V1"),
        )
        per_date_eai_V0 = self.interpolation_strategy.interp_over_hazard_dim(
            per_date_eai_H0V0, per_date_eai_H1V0
        )
        per_date_eai_V1 = self.interpolation_strategy.interp_over_hazard_dim(
            per_date_eai_H0V1, per_date_eai_H1V1
        )
        per_date_eai = self.interpolation_strategy.interp_over_vulnerability_dim(
            per_date_eai_V0, per_date_eai_V1
        )
        return per_date_eai

    ### Fully interpolated metrics ###

    @lazy_property
    def per_date_eai(self) -> np.ndarray:
        """Expected annual impacts per date with changing
        exposure, changing hazard and changing vulnerability.

        """
        return self._calc_eai()

    @lazy_property
    def per_date_aai(self) -> np.ndarray:
        """Average annual impacts per date with changing
        exposure, changing hazard and changing vulnerability.

        """
        return calc_per_date_aais(self.per_date_eai)

    ####################################
    ######## Tidying results ###########

    def calc_eai_gdf(self) -> pd.DataFrame:
        """Convenience function returning a DataFrame from `per_date_eai`.

        This dataframe can easily be merged with one of the snapshot exposure geodataframe.

        Notes
        -----

        The DataFrame from the starting snapshot is used as a basis
        (notably for `value` and `group_id`).

        """
        metric_df = pd.DataFrame(
            self.per_date_eai,
            index=self._date_idx,
            columns=self.snapshot_start.exposure.gdf.index,
        )
        metric_df = metric_df.reset_index().melt(
            id_vars=DEFAULT_PERIOD_INDEX_NAME,
            var_name=COORD_ID_COL_NAME,
            value_name=RISK_COL_NAME,
        )
        if GROUP_ID_COL_NAME in self.snapshot_start.exposure.gdf:
            eai_gdf = self.snapshot_start.exposure.gdf[[GROUP_ID_COL_NAME]]
            eai_gdf[COORD_ID_COL_NAME] = eai_gdf.index
            eai_gdf = eai_gdf.merge(metric_df, on=COORD_ID_COL_NAME)
            eai_gdf = eai_gdf.rename(columns={GROUP_ID_COL_NAME: GROUP_COL_NAME})
        else:
            eai_gdf = metric_df
            eai_gdf[GROUP_COL_NAME] = pd.NA

        eai_gdf[GROUP_COL_NAME] = pd.Categorical(
            eai_gdf[GROUP_COL_NAME], categories=self._groups_id
        )
        eai_gdf[METRIC_COL_NAME] = EAI_METRIC_NAME
        eai_gdf[MEASURE_COL_NAME] = (
            self.measure.name if self.measure else NO_MEASURE_VALUE
        )
        eai_gdf[UNIT_COL_NAME] = self.snapshot_start.exposure.value_unit
        return eai_gdf

    def calc_aai_metric(self) -> pd.DataFrame:
        """Compute a DataFrame of the AAI at each dates of the risk period
        (including changes in exposure, hazard and vulnerability).

        """
        aai_df = pd.DataFrame(
            index=self.date_idx, columns=[RISK_COL_NAME], data=self.per_date_aai
        )
        aai_df[GROUP_COL_NAME] = pd.Categorical(
            [pd.NA] * len(aai_df), categories=self._groups_id
        )
        aai_df[METRIC_COL_NAME] = AAI_METRIC_NAME
        aai_df[MEASURE_COL_NAME] = (
            self.measure.name if self.measure else NO_MEASURE_VALUE
        )
        aai_df[UNIT_COL_NAME] = self.snapshot_start.exposure.value_unit
        aai_df.reset_index(inplace=True)
        return aai_df

    def calc_aai_per_group_metric(self) -> pd.DataFrame | None:
        """Compute a DataFrame of the AAI distinguised per group id in the exposures,
        at each dates of the risk period (including changes in exposure, hazard and vulnerability).

        Notes
        -----

        If group ids changes between starting and ending snapshots of the risk period,
        the AAIs are linearly interpolated (with a warning for transparency).

        """
        if len(self._group_id_E0) < 1 or len(self._group_id_E1) < 1:
            LOGGER.warning(
                "No group id defined in at least one of the Exposures object. "
                "Per group aai will be empty."
            )
            return None

        eai_gdf = self.calc_eai_gdf()
        eai_pres_groups = eai_gdf[
            [
                DEFAULT_PERIOD_INDEX_NAME,
                COORD_ID_COL_NAME,
                GROUP_COL_NAME,
                RISK_COL_NAME,
            ]
        ].copy()
        aai_per_group_df = eai_pres_groups.groupby(
            [DEFAULT_PERIOD_INDEX_NAME, GROUP_COL_NAME], as_index=False, observed=True
        ).agg({RISK_COL_NAME: "sum"})
        if not np.array_equal(self._group_id_E0, self._group_id_E1):
            LOGGER.warning(
                "Group id are changing between present and future snapshot."
                " Per group AAI will be linearly interpolated."
            )
            eai_fut_groups = eai_gdf.copy()
            eai_fut_groups[GROUP_COL_NAME] = pd.Categorical(
                np.tile(self._group_id_E1, len(self.date_idx)),
                categories=self._groups_id,
            )
            aai_fut_groups = eai_fut_groups.groupby(
                [DEFAULT_PERIOD_INDEX_NAME, GROUP_COL_NAME],
                as_index=False,
                observed=False,
            ).agg({RISK_COL_NAME: "sum"})
            aai_per_group_df[RISK_COL_NAME] = linear_convex_combination(
                aai_per_group_df[RISK_COL_NAME].to_numpy(),
                aai_fut_groups[RISK_COL_NAME].to_numpy(),
            )

        aai_per_group_df[METRIC_COL_NAME] = AAI_METRIC_NAME
        aai_per_group_df[MEASURE_COL_NAME] = (
            self.measure.name if self.measure else NO_MEASURE_VALUE
        )
        aai_per_group_df[UNIT_COL_NAME] = self.snapshot_start.exposure.value_unit
        return aai_per_group_df

    def calc_return_periods_metric(self, return_periods: list[int]) -> pd.DataFrame:
        """Compute a DataFrame of the estimated impacts for a list of return
        periods, at each dates of the risk period (including changes in exposure,
        hazard and vulnerability).

        Parameters
        ----------

        return_periods : list of int
            The return periods to estimate impacts for.


        Notes
        -----

        Computing return period impacts normally requires ordering events by
        their impact magnitude. This method instead interpolates impacts at the
        specified return period directly, which is an approximation.

        This may be improved in the future by building concatenated hazard and
        impacts matrix corresponding to all possible cases.
        """

        per_date_rp_H0V0, per_date_rp_H1V0, per_date_rp_H0V1, per_date_rp_H1V1 = (
            self._per_date_return_periods("H0V0", return_periods),
            self._per_date_return_periods("H1V0", return_periods),
            self._per_date_return_periods("H0V1", return_periods),
            self._per_date_return_periods("H1V1", return_periods),
        )
        per_date_rp_V0 = self.interpolation_strategy.interp_over_hazard_dim(
            per_date_rp_H0V0, per_date_rp_H1V0
        )
        per_date_rp_V1 = self.interpolation_strategy.interp_over_hazard_dim(
            per_date_rp_H0V1, per_date_rp_H1V1
        )
        per_date_rp = self.interpolation_strategy.interp_over_vulnerability_dim(
            per_date_rp_V0, per_date_rp_V1
        )
        rp_df = pd.DataFrame(
            index=self.date_idx, columns=return_periods, data=per_date_rp
        ).melt(value_name=RISK_COL_NAME, var_name="rp", ignore_index=False)
        rp_df.reset_index(inplace=True)
        rp_df[GROUP_COL_NAME] = pd.Categorical(
            [pd.NA] * len(rp_df), categories=self._groups_id
        )
        rp_df[METRIC_COL_NAME] = RP_VALUE_PREFIX + "_" + rp_df["rp"].astype(str)
        rp_df = rp_df.drop("rp", axis=1)
        rp_df[MEASURE_COL_NAME] = (
            self.measure.name if self.measure else NO_MEASURE_VALUE
        )
        rp_df[UNIT_COL_NAME] = self.snapshot_start.exposure.value_unit
        return rp_df

    def calc_risk_contributions_metric(self) -> pd.DataFrame:
        """Compute a DataFrame of the individual contributions of risk (impact),
        at each dates of the risk period (including changes in exposure,
        hazard and vulnerability).

        """
        aai_changes_hazard_only = self.interpolation_strategy.interp_over_hazard_dim(
            self._per_date_aais_interp("E0H0V0"), self._per_date_aais_interp("E0H1V0")
        )
        aai_changes_vulnerability_only = (
            self.interpolation_strategy.interp_over_vulnerability_dim(
                self._per_date_aais_interp("E0H0V0"),
                self._per_date_aais_interp("E0H0V1"),
            )
        )
        metric_df = pd.DataFrame(
            {
                CONTRIBUTION_TOTAL_RISK_NAME: self.per_date_aai,
                CONTRIBUTION_BASE_RISK_NAME: self.per_date_aai[0],
                CONTRIBUTION_EXPOSURE_NAME: self._per_date_aais_interp("H0V0")
                - self.per_date_aai[0],
                CONTRIBUTION_HAZARD_NAME: aai_changes_hazard_only
                - self.per_date_aai[0],
                CONTRIBUTION_VULNERABILITY_NAME: aai_changes_vulnerability_only
                - self.per_date_aai[0],
            },
            index=self.date_idx,
        )
        metric_df[CONTRIBUTION_INTERACTION_TERM_NAME] = metric_df[
            CONTRIBUTION_TOTAL_RISK_NAME
        ] - (
            metric_df[CONTRIBUTION_BASE_RISK_NAME]
            + metric_df[CONTRIBUTION_EXPOSURE_NAME]
            + metric_df[CONTRIBUTION_HAZARD_NAME]
            + metric_df[CONTRIBUTION_VULNERABILITY_NAME]
        )
        metric_df = metric_df.melt(
            value_vars=[
                CONTRIBUTION_BASE_RISK_NAME,
                CONTRIBUTION_EXPOSURE_NAME,
                CONTRIBUTION_HAZARD_NAME,
                CONTRIBUTION_VULNERABILITY_NAME,
                CONTRIBUTION_INTERACTION_TERM_NAME,
            ],
            var_name=METRIC_COL_NAME,
            value_name=RISK_COL_NAME,
            ignore_index=False,
        )
        metric_df.reset_index(inplace=True)
        metric_df[GROUP_COL_NAME] = pd.Categorical(
            [pd.NA] * len(metric_df), categories=self._groups_id
        )
        metric_df[MEASURE_COL_NAME] = (
            self.measure.name if self.measure else NO_MEASURE_VALUE
        )
        metric_df[UNIT_COL_NAME] = self.snapshot_start.exposure.value_unit
        return metric_df


####################################
### Metrics from impact matrices ###


def calc_per_date_eais(imp_mats: list[csr_matrix], frequency: np.ndarray) -> np.ndarray:
    """Calculate expected average impact (EAI) values from a list of impact matrices
    corresponding to impacts at different dates (with possible changes along
    exposure, hazard and vulnerability).

    Parameters
    ----------
    imp_mats : list of np.ndarray
        List of impact matrices.
    frequency : np.ndarray
        Hazard frequency values.

    Returns
    -------
    np.ndarray
        2D array of EAI (1D) for each dates.

    """
    return np.array(
        [ImpactCalc.eai_exp_from_mat(imp_mat, frequency) for imp_mat in imp_mats]
    )


def calc_per_date_aais(per_date_eai_exp: np.ndarray) -> np.ndarray:
    """Calculate per_date aggregate annual impact (AAI) values
    resulting from a list arrays corresponding to EAI at different
    dates (with possible changes along exposure, hazard and vulnerability).

    Parameters
    ----------
    per_date_eai_exp: np.ndarray
        EAIs arrays.

    Returns
    -------
    np.ndarray
        1D array of AAI (0D) for each dates.
    """
    return np.array(
        [ImpactCalc.aai_agg_from_eai_exp(eai_exp) for eai_exp in per_date_eai_exp]
    )


def calc_per_date_rps(
    imp_mats: list[csr_matrix],
    frequency: np.ndarray,
    frequency_unit: str,
    return_periods: list[int],
) -> np.ndarray:
    """Calculate per date return period impact values from a
    list of impact matrices corresponding to impacts at different
    dates (with possible changes along exposure, hazard and vulnerability).

    Parameters
    ----------
    imp_mats: list of scipy.crs_matrix
        List of impact matrices.
    frequency: np.ndarray
        Frequency values.
    return_periods : list of int
        Return periods to calculate impact values for.

    Returns
    -------
    np.ndarray
        2D array of impacts per return periods (1D) for each dates.

    """
    return np.array(
        [
            calc_freq_curve(imp_mat, frequency, frequency_unit, return_periods).impact
            for imp_mat in imp_mats
        ]
    )


def calc_freq_curve(
    imp_mat_intrpl, frequency, frequency_unit, return_per=None
) -> ImpactFreqCurve:
    """Calculate the estimated impacts for given return periods.

    Parameters
    ----------

    imp_mat_intrpl: scipy.csr_matrix
        An impact matrix.
    frequency: np.ndarray
        The frequency of the hazard.
    return_per: np.ndarray
        The return periods to compute impacts for.

    Returns
    -------
    np.ndarray
       The estimated impacts for the different return periods.

    """

    at_event = np.sum(imp_mat_intrpl, axis=1).A1

    # Sort descendingly the impacts per events
    sort_idxs = np.argsort(at_event)[::-1]
    # Calculate exceedence frequency
    exceed_freq = np.cumsum(frequency[sort_idxs])
    # Set return period and impact exceeding frequency
    ifc_return_per = 1 / exceed_freq[::-1]
    ifc_impact = at_event[sort_idxs][::-1]

    if return_per is not None:
        interp_imp = np.interp(return_per, ifc_return_per, ifc_impact)
        ifc_return_per = return_per
        ifc_impact = interp_imp

    return ImpactFreqCurve(
        return_per=ifc_return_per,
        impact=ifc_impact,
        frequency_unit=frequency_unit,
        label="Exceedance frequency curve",
    )
