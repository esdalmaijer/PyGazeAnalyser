import unittest

import numpy

from pygazeanalyser.detectors import blink_detection


class BlinkDetectionTests(unittest.TestCase):
    def test_detects_first_sample_blink_and_keeps_later_blink_aligned(self):
        x = numpy.array([0, 0, 1, 0, 0, 1])
        timestamps = numpy.array([100, 105, 115, 130, 140, 155])

        starts, ends = blink_detection(x, x, timestamps, minlen=2)

        self.assertEqual(starts, [[100], [130]])
        self.assertEqual(ends, [[100, 115, 15], [130, 155, 25]])

    def test_still_requires_enough_samples_and_a_recorded_end(self):
        x = numpy.array([0, 1, 0, 0])

        actual = blink_detection(x, x, numpy.arange(x.size), minlen=2)

        self.assertEqual(actual, ([], []))

    def test_still_uses_the_configured_missing_value_on_both_axes(self):
        x = numpy.array([-1, -1, 1, -1, -1])
        y = numpy.array([1, -1, 1, -2, -1])

        actual = blink_detection(x, y, numpy.arange(x.size), missing=-1, minlen=1)

        self.assertEqual(actual, ([[1]], [[1, 2, 1]]))
