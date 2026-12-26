"""Train two small regressors and inspect their predictions and learned curves."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from kan import make_kan


def samples(seed):
    rng = torch.Generator().manual_seed(seed)
    x = 2 * torch.rand((768, 2), generator=rng) - 1
    y = torch.sin(torch.pi * x[:, :1] + x[:, 1:].square())
    return (x[:512], y[:512]), (x[512:], y[512:])


def fit(model, train, steps):
    x, y = train
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def edge_curves(model):
    # Each value depends on just one coordinate. Sweeping all coordinates
    # together samples every individual edge in a single batched evaluation.
    t = torch.linspace(-1, 1, 101)
    first = model[0].edges(t[:, None].expand(-1, 2))
    last = model[1].edges(t[:, None].expand(-1, 4))
    curves = {
        f"x{i} to h{j}": first[:, j, i].tolist() for i in range(2) for j in range(4)
    }
    curves.update({f"h{j} to output": last[:, 0, j].tolist() for j in range(4)})
    return t.tolist(), curves


def edge_plot(curves):
    """Use the same axes for all twelve curves so magnitudes are comparable."""
    limit = max(0.01, max(abs(v) for series in curves.values() for v in series))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 652" '
        'font-family="system-ui, sans-serif" fill="#172643">',
        "<title>Trained functions along the twelve edges of a spline KAN</title>",
        '<rect width="960" height="652" fill="#f4f6fa"/>',
        '<text x="22" y="38" font-size="24" font-weight="700">Learned edge functions</text>',
        f'<text x="22" y="64" font-size="15">Input −1 to 1 · contribution ±{limit:.3f}'
        " · axes cross at zero · each column follows one hidden unit</text>",
    ]
    for k, (name, series) in enumerate(curves.items()):
        row, col = divmod(k, 4)
        points = " ".join(
            f"{16 + 192 * i / (len(series) - 1):.2f},{100 - 59 * v / limit:.2f}"
            for i, v in enumerate(series)
        )
        color = ("#126d76", "#335ab5", "#ad4c16")[row]
        svg.extend(
            [
                f'<g transform="translate({14 + 236 * col} {84 + 186 * row})">',
                '<rect width="224" height="174" rx="10" fill="#fff"/>',
                f'<text x="15" y="25" font-size="15" font-weight="600">{name}</text>',
                '<path d="M16 100H208 M112 41V159" stroke="#c6cfdb"/>',
                f'<polyline fill="none" stroke="{color}" stroke-width="2.8" points="{points}"/>',
                "</g>",
            ]
        )
    return "\n".join([*svg, "</svg>"])


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def run(out: Path, seed=17, steps=500):
    if steps <= 0:
        raise ValueError("steps must be positive")
    train, test = samples(seed)
    x, y = test
    torch.manual_seed(seed)
    models = {
        "kan": make_kan(),
        "mlp": nn.Sequential(nn.Linear(2, 36), nn.SiLU(), nn.Linear(36, 1)),
    }
    metrics = {
        "seed": seed,
        "steps": steps,
        "train_rows": len(train[0]),
        "test_rows": len(x),
    }
    predictions = []
    for name, model in models.items():
        fit(model, train, steps)
        model.eval()
        with torch.no_grad():
            pred = model(x)
            metrics[name] = {
                "parameters": sum(p.numel() for p in model.parameters()),
                "train_rmse": F.mse_loss(model(train[0]), train[1]).sqrt().item(),
                "test_rmse": F.mse_loss(pred, y).sqrt().item(),
            }
            predictions.append(pred)

    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_table(
        out / "predictions.csv",
        ["x0", "x1", "target", *models],
        torch.cat([x, y, *predictions], dim=1).tolist(),
    )
    t, curves = edge_curves(models["kan"])
    write_table(out / "edges.csv", ["input", *curves], zip(t, *curves.values()))
    (out / "edges.svg").write_text(edge_plot(curves), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.out, args.seed, args.steps), indent=2))
