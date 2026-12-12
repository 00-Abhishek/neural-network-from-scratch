"""A two-input binary classifier. Every derivative is computed explicitly."""
import json
from math import cos, exp, isfinite, log1p, pi, sin, sqrt, tanh
from pathlib import Path
from random import Random


def sigmoid(z):
    # Evaluating exp on a nonpositive argument avoids overflow for large |z|.
    e = exp(-abs(z))
    return 1 / (1 + e) if z >= 0 else e / (1 + e)


def cross_entropy(z, target):
    """Binary cross-entropy from the logit, stable even when p rounds to 0 or 1."""
    return max(z, 0) - target * z + log1p(exp(-abs(z)))


class Network:
    """Each row stores [w_x, w_y, hidden_bias, output_weight]."""
    def __init__(self, width=8, seed=42):
        if not 1 <= width <= 128:
            raise ValueError("Hidden layer must contain between 1 and 128 neurons.")
        rng = Random(seed)
        scale = sqrt(6 / (width + 2))
        self.units = [[rng.uniform(-scale, scale) for _ in range(4)] for _ in range(width)]
        self.bias = 0.0

    def forward(self, x, y):
        hidden = [tanh(wx*x + wy*y + b) for wx, wy, b, _ in self.units]
        logit = self.bias + sum(h * row[3] for h, row in zip(hidden, self.units))
        return hidden, logit

    def predict(self, x, y):
        return sigmoid(self.forward(x, y)[1])

    def gradients(self, x, y, target):
        """Derivative of BCE with respect to the output logit is p - target."""
        hidden, z = self.forward(x, y)
        error = sigmoid(z) - target
        gradients = []
        for h, row in zip(hidden, self.units):
            # Chain rule through the output weight and the tanh nonlinearity.
            delta = error * row[3] * (1 - h*h)
            gradients.append([delta*x, delta*y, delta, error*h])
        return gradients, error

    def step(self, sample, rate):
        gradients, db = self.gradients(*sample)
        for row, grad in zip(self.units, gradients):
            for j, derivative in enumerate(grad):
                row[j] -= rate * derivative
        self.bias -= rate * db

    def metrics(self, rows):
        loss, hits = 0.0, 0
        for x, y, target in rows:
            _, z = self.forward(x, y)
            loss += cross_entropy(z, target)
            hits += (z >= 0) == target
        return loss / len(rows), hits / len(rows)

    def fit(self, rows, epochs=60, rate=0.05, seed=7):
        if not rows or epochs <= 0 or not 0 < rate <= 1:
            raise ValueError("Provide training rows, positive epochs and a rate in (0, 1].")
        rng = Random(seed)
        batch = list(rows)
        history = [self.metrics(batch)[0]]
        for _ in range(epochs):
            rng.shuffle(batch)
            for sample in batch:
                self.step(sample, rate)
            history.append(self.metrics(batch)[0])
        return history

    def save(self, path):
        data = {"units": self.units, "bias": self.bias}
        Path(path).write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("units"), list):
            raise ValueError("Invalid network file.")
        model = cls(len(data["units"]))
        for unit in data["units"]:
            if not isinstance(unit, list) or len(unit) != 4:
                raise ValueError("A hidden unit needs four weights.")
        weights = [data.get("bias")] + [v for row in data["units"] for v in row]
        if not all(type(v) in (int, float) and isfinite(v) for v in weights):
            raise ValueError("Weights must be finite numbers.")
        model.units, model.bias = data["units"], data["bias"]
        return model


def dataset(kind, size, seed):
    """Generate separate samples for training and evaluation."""
    rng = Random(seed)
    rows = []
    for i in range(size):
        if kind == "rings":
            label = i % 2
            angle = rng.uniform(0, 2*pi)
            radius = rng.gauss(0.38 if label == 0 else 0.93, 0.105)
            x, y = radius*cos(angle), radius*sin(angle)
        elif kind == "xor":
            x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
            label = int((x < 0) != (y < 0))
        else:
            raise ValueError("Choose rings or xor.")
        rows.append((x, y, label))
    return rows


def experiment(kind="rings", width=8, epochs=60, rate=0.05, seed=42):
    train = dataset(kind, 240, 100)
    test = dataset(kind, 120, 200)
    model = Network(width, seed)
    history = model.fit(train, epochs, rate, seed)
    return model, history, test
