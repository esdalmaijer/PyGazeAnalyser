import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy
from matplotlib import image, pyplot

from pygazeanalyser.gazeplotter import draw_heatmap


class DrawHeatmapTests(unittest.TestCase):
    def test_draws_weighted_heatmap_without_an_image(self):
        fixations = [[100, 200, 100, 100, 120], [300, 500, 200, 400, 200]]

        fig = draw_heatmap(fixations, (512, 384))
        self.addCleanup(pyplot.close, fig)
        heatmap = fig.axes[0].images[-1].get_array()

        self.assertEqual(heatmap.shape, (384, 512))
        self.assertEqual(
            numpy.unravel_index(heatmap.argmax(), heatmap.shape), (200, 400)
        )
        self.assertAlmostEqual(heatmap[120, 100], 100)
        self.assertAlmostEqual(heatmap[200, 400], 200)
        self.assertTrue(numpy.ma.is_masked(heatmap[0, 0]))

    def test_saves_heatmap_over_the_example_image(self):
        background = (
            Path(__file__).resolve().parents[1] / "examples/analysis/imgs/lecture.jpg"
        )
        fixations = [[0, 200, 200, 540.25, 384.75]]

        with TemporaryDirectory() as directory:
            output = Path(directory) / "heatmap.png"
            fig = draw_heatmap(
                fixations, (1024, 768), str(background), savefilename=str(output)
            )
            self.addCleanup(pyplot.close, fig)
            background_layer, heatmap_layer = fig.axes[0].images
            heatmap = heatmap_layer.get_array()

            self.assertEqual(background_layer.get_array().shape, (768, 1024, 3))
            self.assertEqual(
                numpy.unravel_index(heatmap.argmax(), heatmap.shape), (384, 540)
            )
            self.assertEqual(image.imread(output).shape[:2], (768, 1024))
