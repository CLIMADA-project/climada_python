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

Tests for centroid validation when constructing tropical cyclone hazards.
"""

import unittest
from pathlib import Path

import numpy as np

from climada.hazard import Centroids, TCTracks, TropCyclone


class TestTropCycloneCentroids(unittest.TestCase):
    """Exercise centroid validation with a local storm track."""

    @classmethod
    def setUpClass(cls):
        track_file = Path(__file__).parent / "data" / "trac_brb_test.csv"
        cls.tracks = TCTracks.from_processed_ibtracs_csv(track_file)
        cls.tracks.equal_timestep()

    def test_duplicate_centroids(self):
        """Reject identical coordinate pairs before constructing windfields."""
        centroids = Centroids(
            lat=[14.0, 14.0, 14.0, 14.3],
            lon=[-61.0, -61.2, -61.2, -61.0],
        )

        with self.assertRaisesRegex(ValueError, "unique coordinate"):
            TropCyclone.from_tracks(
                self.tracks, centroids, ignore_distance_to_coast=True
            )

    def test_unique_centroids(self):
        """Repeated individual coordinate components are valid."""
        centroids = Centroids(
            lat=[14.0, 14.0, 14.3],
            lon=[-61.0, -61.2, -61.0],
        )

        hazard = TropCyclone.from_tracks(
            self.tracks, centroids, ignore_distance_to_coast=True
        )

        self.assertEqual(hazard.intensity.shape, (1, 3))
        hazard.intensity.check_format(full_check=True)
        np.testing.assert_array_equal(hazard.centroids.coord, centroids.coord)
        self.assertGreater(hazard.intensity.nnz, 0)

    def test_equivalent_longitudes(self):
        """Equivalent longitudes in different ranges remain valid coordinates."""
        centroids = Centroids(lat=[14.0, 14.0], lon=[-61.2, 298.8])

        hazard = TropCyclone.from_tracks(
            self.tracks, centroids, ignore_distance_to_coast=True
        )

        self.assertEqual(hazard.intensity.shape, (1, 2))
        hazard.intensity.check_format(full_check=True)
        self.assertGreater(hazard.intensity.nnz, 0)
        np.testing.assert_allclose(
            hazard.intensity.toarray()[0, 0], hazard.intensity.toarray()[0, 1]
        )
