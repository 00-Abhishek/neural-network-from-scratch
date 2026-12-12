"""Train a neural net from scratch, explore its boundary or load saved weights."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from network import Network, experiment
from web import serve


def boundary(model, test):
    """Color each tile by its predicted class. Dots show true test labels."""
    svg = ['<svg viewBox="0 0 360 360" role="img" aria-label="Decision regions and labelled test data">']
    for row in range(36):
        for col in range(36):
            x, y = (col - 17.5)/13, (17.5 - row)/13
            p = model.predict(x, y)
            color = "#a6dcd8" if p < 0.5 else "#fac197"
            svg.append(f'<rect x="{col*10}" y="{row*10}" width="10.2" height="10.2" '
                       f'fill="{color}" opacity="{0.2 + 1.4*abs(p-0.5):.2f}"/>')
    svg.append('<path d="M180 0V360 M0 180H360" stroke="#183249" opacity=".25"/>')
    for x, y, label in test:
        color = "#00665f" if label == 0 else "#b5470b"
        ring = "#132743" if (model.predict(x, y) >= 0.5) != label else "#fff"
        svg.append(f'<circle cx="{180 + x*130:.1f}" cy="{180 - y*130:.1f}" r="4.1" '
                   f'fill="{color}" stroke="{ring}" stroke-width="1.4"/>')
    return "".join(svg) + "</svg>"


def curve(history):
    peak = max(history)
    points = " ".join(f"{5+340*i/(len(history)-1):.2f},{148-140*v/peak:.2f}"
                      for i, v in enumerate(history))
    return f"""<svg viewBox="0 0 350 178" role="img" aria-label="Training loss by epoch">
    <path d="M5 8H345 M5 78H345 M5 148H345" stroke="#dde2ed"/>
    <polygon fill="#d2eae6" points="5,148 {points} 345,148"/>
    <polyline points="{points}" stroke="#046661" stroke-width="2.5" fill="none"/>
    <g font-size="12" fill="#53627b"><text x="5" y="170">Epoch 0</text>
    <text x="345" y="170" text-anchor="end">Epoch {len(history)-1}</text></g></svg>"""


def render(data):
    kind, width = data.get("kind", "rings"), int(data.get("width", 8))
    epochs, rate = int(data.get("epochs", 60)), float(data.get("rate", .05))
    if not 1 <= width <= 24 or not 1 <= epochs <= 250 or not .001 <= rate <= 1:
        raise ValueError("Use 1–24 neurons, 1–250 epochs and a rate from 0.001 to 1.")
    model, history, test = experiment(kind, width, epochs, rate)
    loss, accuracy = model.metrics(test)
    return f"""<div class="kicker">2 inputs · {width} hidden units · 1 output</div>
    <h1>Neural network lab</h1><p>Change a setting and retrain on the same 240 points.</p>
    <section><form method="post" class="row" style="align-items:end">
    <label>Dataset<br><select name="kind"><option value="rings">Rings</option>
    <option value="xor" {'selected' if kind == 'xor' else ''}>XOR</option></select></label>
    <label>Neurons<input name="width" type="number" min="1" max="24" value="{width}" required></label>
    <label>Epochs<input name="epochs" type="number" min="1" max="250" value="{epochs}" required></label>
    <label>Learning rate<input name="rate" type="number" step=".001" min=".001" max="1" value="{rate}" required></label>
    <button>Train model</button></form></section>
    <div class="grid"><section><h2>Decision boundary</h2>
    <p>Dots show actual classes. Dark outlines mark errors.</p>{boundary(model, test)}
    <p><b style="color:#00665f">● Class 0</b> &nbsp; <b style="color:#b5470b">● Class 1</b></p></section>
    <section><small>Test accuracy</small><div class="big">{accuracy:.1%}</div>
    <p>{round(accuracy*len(test))} of {len(test)} new points · test loss {loss:.4f}</p>
    <hr><h2>Training loss</h2><p>Binary cross-entropy · {history[0]:.4f} → {history[-1]:.4f}</p>
    {curve(history)}<p>Try a single hidden neuron. Can it separate the two rings?</p></section></div>"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["demo", "train", "predict", "serve"], nargs="?", default="demo")
    parser.add_argument("--dataset", choices=["rings", "xor"], default="rings")
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--rate", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, default=Path("network.json"))
    parser.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"), default=(.2, -.1))
    parser.add_argument("--port", type=int, default=8053)
    args = parser.parse_args()
    try:
        if args.action == "serve":
            return serve("Contour", "#046661", render, args.port)
        if not all(isfinite(v) for v in args.point):
            parser.error("Use finite coordinates.")
        if args.action == "predict":
            model = Network.load(args.model)
        else:
            model, history, test = experiment(args.dataset, args.width, args.epochs, args.rate, args.seed)
            loss, accuracy = model.metrics(test)
            print(f"{args.dataset} | 2 -> {args.width} -> 1 | {args.epochs} epochs")
            print(f"Training loss: {history[0]:.4f} -> {history[-1]:.4f}")
            print(f"Test loss: {loss:.4f} | accuracy: {accuracy:.2%} on {len(test)} points")
            if args.action == "train":
                model.save(args.model)
                print("Saved", args.model)
        p = model.predict(*args.point)
        print(f"Input {tuple(args.point)} | p(class 1) = {p:.4f} | class {int(p >= .5)}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
