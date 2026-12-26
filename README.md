# Spline KAN

How does a network learn a curve on each connection? Fit a small
Kolmogorov–Arnold network (KAN) to a sine wave whose phase depends on a
second input. Inspect all twelve learned curves and compare predictions
with a multilayer perceptron (MLP) of nearly the same parameter count.
The experiment runs on CPU and generates its own data.

## Run

Use a Python environment with PyTorch support. The example below was
tested with Python 3.13 and PyTorch 2.9.1.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

Open `results/edges.svg` in a browser. Pick a column to follow one hidden
unit. The first two panels show the contributions from inputs x0 and x1.
Add those values to find the hidden unit's value. Use that sum as the input
to the curve in the bottom panel. The four bottom contributions add up to
the prediction. Every panel uses the same scales.

For a second run, use `python demo.py --seed 25 --steps 750 --out second-run`.
Reusing a directory replaces its four result files.

## How it works

The training target is $y = \sin(\pi x_0 + x_1^2)$, with independent
uniform inputs between −1 and 1. This makes the effect of changing one
input depend on the other. Two layers can model that interaction.

```mermaid
flowchart LR
    T[512 training pairs] --> A[8 input curves]
    A --> H[4 hidden sums]
    H --> B[4 output curves]
    B --> K[Sum to predict]
    T --> M[36-unit SiLU MLP]
    K --> R[Compare RMSE]
    M --> R
    E[256 held-out pairs] --> R
    R --> P[Metrics and predictions]
    A --> C[Edge samples and plot]
    B --> C
```

Each edge learns eleven control values for a cubic spline and one scale
for a SiLU residual. Its contribution for input $t$ is

$$
\phi(t) = a\,\mathrm{SiLU}(t) + \sum_{k=0}^{10} c_k B_{k,3}(\mathrm{clip}(t,-1,1)).
$$

The cubic basis uses eight equal intervals. Repeating the endpoint knots
four times makes each endpoint select its outermost control. The knots
stay fixed while backpropagation adjusts the controls and scale on each
edge. Hidden sums can fall outside the plot range. There the spline holds
its boundary value and the SiLU term still varies.

## Example run

Both models use full-batch Adam for 500 steps at a learning rate of 0.02
with seed 17. Only training pairs enter the optimization.

| Model | Parameters | Train RMSE | Held-out RMSE |
| --- | ---: | ---: | ---: |
| Spline KAN, 2 → 4 → 1 | 144 | 0.00237 | 0.00832 |
| SiLU MLP, 2 → 36 → 1 | 145 | 0.04993 | 0.05733 |

Lower root mean squared error (RMSE) means closer predictions. These
numbers describe one synthetic function and one seed. Equal step counts
can require different amounts of computation, and either model may benefit
from tuning. Results may vary with the PyTorch build.

## Code map

| File | Responsibility |
| --- | --- |
| `kan.py` | Evaluates cubic basis functions by the Cox–de Boor recurrence, applies per-edge parameters and stacks the two summing layers. |
| `demo.py` | Generates pairs, fits both models, scores them and samples the KAN edges. Writes `metrics.json`, `predictions.csv`, `edges.csv` and `edges.svg`. |
| `test_kan.py` | Checks the basis, boundary derivatives, edge sums, gradients, data split and end-to-end training. Recomputes held-out scores from the exported predictions. |
| `requirements.txt` | Declares PyTorch, the only external dependency. |
| `.gitignore` | Excludes caches, generated results and model files. |

## References

This is an independent fixed-grid implementation. See the
[KAN paper](https://arxiv.org/abs/2404.19756) for the architecture and
[pykan](https://github.com/KindXiaoming/pykan) for a full implementation
with additional tools for interpreting networks.
