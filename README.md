# Contour · Neural network from scratch

Train a nonlinear classifier with plain Python lists and the standard math library. No NumPy, PyTorch, automatic differentiation or data downloads. Requires Python 3.10+.

```powershell
python main.py
python main.py serve
```

Open [the lab](http://127.0.0.1:8053). Set the hidden layer to **one neuron**, train, then switch back to eight. The background shows model predictions. The dots are held-out labels. A dark outline identifies each mistake.

## Train and reuse a model

```powershell
python main.py train --dataset xor --epochs 60 --width 8 --rate 0.05 --model network.json
python main.py predict --model network.json --point -0.8 0.4
python -m unittest -v
```

The JSON file stores the learned weights and biases. The browser retrains on each submission without changing saved files.

## Inside the network

- **Forward pass.** Each hidden unit receives x and y, adds a bias and applies tanh. A weighted sum of hidden activations produces a logit. A sigmoid maps it to a class score.
- **Backward pass.** Binary cross-entropy gives an output derivative of prediction minus target. Multiply it by the output weight and the tanh derivative to obtain the hidden gradient. Compute all gradients before updating any weights.
- **Optimization.** Stochastic gradient descent visits a shuffled copy of the training examples each epoch. A finite-difference test checks every weight and bias of a small network to seven decimal places.

## Reproduce the demo

Training uses 240 synthetic points and testing uses 120 independently generated points. Data seeds are 100 and 200. With initialization and shuffle seed 42, eight neurons, 60 epochs and learning rate 0.05, a Python 3.14 run gave the following results.

| Dataset | Initial training loss | Final training loss | Correct on test set |
|---|---:|---:|---:|
| Noisy concentric rings | 0.7094 | 0.0387 | 118 / 120 |
| Continuous XOR | 0.7127 | 0.0625 | 116 / 120 |

These are two-dimensional teaching problems. Repeatedly tuning on the displayed test examples makes them a validation set. Use a fresh seed for an independent final evaluation.
