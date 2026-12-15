# WEAR-HQNN
Implementing and evaluating quantum-inspired circuits in WEAR dataset

## Quantum models

Run the original quantum model (Basic Entangler Layer) with:

```bash
python main.py --mode dummy --model quantum
```

Run the otherwise-identical model with Strongly Entangling Layers (SEL) with:

```bash
python main.py --mode dummy --model quantum-sel
```

Both quantum models use the same CNN–LSTM, projection, and Y-rotation angle
embedding. The projection maps circuit inputs to `[0, π]`; the angle embedding
uses those values unchanged. The SEL circuit replaces the original variational
layer with trainable `Rot` gates and cyclic CNOT entanglers. Classical
convolutional and linear weights use Xavier uniform initialization; LSTM gate
weights are initialized with Xavier uniform initialization and biases are zeroed.
Quantum rotation parameters use the small-angle initialization
`Uniform(0, π / (pN))`, with `p` circuit layers and `N` qubits, adapted from
Park, Kang, and Huh, ["Hardware-efficient ansatz without barren plateaus in any
depth"](https://arxiv.org/abs/2403.04844). The paper's results rely on its
hardware-efficient-ansatz assumptions, so this initialization is a
literature-informed choice rather than a guarantee for this model.