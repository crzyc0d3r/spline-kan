import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import torch

from demo import edge_curves, run, samples
from kan import SplineLayer, cubic_basis, make_kan


def setUpModule():
    torch.set_num_threads(1)


class BasisTests(unittest.TestCase):
    def test_partition_of_unity_at_knots_and_between_them(self):
        layer = SplineLayer(1, 1).double()
        x = torch.linspace(-1, 1, 257, dtype=torch.double)
        basis = cubic_basis(x, layer.knots)
        self.assertEqual(basis.shape, (257, 11))
        self.assertTrue((basis >= 0).all())
        self.assertTrue(((basis > 0).sum(-1) <= 4).all())
        torch.testing.assert_close(basis.sum(-1), torch.ones_like(x))

    def test_endpoints_and_tails(self):
        layer = SplineLayer(1, 1)
        actual = cubic_basis(torch.tensor([-3.0, -1.0, 1.0, 3.0]), layer.knots)
        torch.testing.assert_close(actual, torch.eye(11)[[0, 0, 10, 10]])

    def test_one_interval_has_bernstein_basis(self):
        layer = SplineLayer(1, 1, intervals=1)
        t = torch.linspace(0, 1, 21)
        expected = torch.stack(
            ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3), dim=-1
        )
        torch.testing.assert_close(cubic_basis(2 * t - 1, layer.knots), expected)

    def test_finite_gradient_including_repeated_knots(self):
        layer = SplineLayer(1, 1)
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
        (cubic_basis(x, layer.knots) @ torch.arange(11.0)).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(x.grad, torch.tensor([0.0, 12.0, 4.0, 12.0, 0.0]))


class NetworkTests(unittest.TestCase):
    def test_edge_sum_matches_known_controls(self):
        layer = SplineLayer(2, 1)
        with torch.no_grad():
            layer.controls[0, 0].fill_(3)
            layer.controls[0, 1].fill_(-2)
            layer.scale.copy_(torch.tensor([[0.0, 2.0]]))
        x = torch.tensor([[0.0, -2.0], [0.3, 0.2], [0.5, 2.0]])
        second = 2 * x[:, 1] * x[:, 1].sigmoid() - 2
        torch.testing.assert_close(layer.edges(x)[:, 0, 1], second)
        torch.testing.assert_close(layer(x)[:, 0], 3 + second)

    def test_validation(self):
        with self.assertRaises(ValueError):
            SplineLayer(2, 1, intervals=0)
        with self.assertRaises(ValueError):
            make_kan()(torch.ones(4, 3))

    def test_autograd_through_both_layers(self):
        torch.manual_seed(21)
        model = make_kan().double()
        x = torch.tensor(
            [[0.16, -0.57], [0.83, 0.09]], dtype=torch.double, requires_grad=True
        )
        self.assertTrue(torch.autograd.gradcheck(model, (x,)))
        model(x).square().mean().backward()
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_curves_reproduce_individual_edges(self):
        model = make_kan()
        t, curves = edge_curves(model)
        self.assertEqual(len(curves), 12)
        inputs = torch.tensor([[t[35], t[71]]])
        expected = [
            curves[f"x0 to h{j}"][35] + curves[f"x1 to h{j}"][71] for j in range(4)
        ]
        torch.testing.assert_close(model[0](inputs), torch.tensor([expected]))


class TrainingTests(unittest.TestCase):
    def test_seeded_disjoint_inputs(self):
        (train, _), (test, _) = samples(17)
        self.assertEqual(len(torch.unique(torch.cat((train, test)), dim=0)), 768)
        torch.testing.assert_close(samples(17)[1][0], test)

    def test_default_fit_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            metrics = run(out)
            self.assertEqual(json.loads((out / "metrics.json").read_text()), metrics)
            self.assertEqual(metrics["kan"]["parameters"], 144)
            self.assertEqual(metrics["mlp"]["parameters"], 145)
            with (out / "predictions.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 256)
            for key in ("kan", "mlp"):
                error = sum((float(r[key]) - float(r["target"])) ** 2 for r in rows)
                self.assertAlmostEqual(
                    math.sqrt(error / len(rows)), metrics[key]["test_rmse"], places=6
                )
                self.assertLess(metrics[key]["test_rmse"], 0.2)
            with (out / "edges.csv").open(newline="") as f:
                edges = list(csv.reader(f))
            self.assertEqual(len(edges), 102)
            self.assertTrue(all(len(row) == 13 for row in edges))
            self.assertEqual(
                len(ElementTree.parse(out / "edges.svg").findall(".//{*}polyline")), 12
            )


if __name__ == "__main__":
    unittest.main()
