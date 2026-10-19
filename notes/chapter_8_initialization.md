
# Chapter 8 — Weight Initialization

## Chapter Overview

Weight initialization assigns starting values to a neural network's trainable weights before training begins. Initialization affects the scale of activations and gradients, and can influence how reliably optimization succeeds.

This chapter covered:
- Why initialization matters and why identical weight initialization causes a symmetry problem.
- Xavier Uniform and Xavier Normal.
- He initialization.
- Practical initialization choices and framework defaults.
- Implementation and testing in MyDL.
- An experiment comparing He, Xavier Uniform, and a mixed strategy on XOR.

---

# Lesson 1 — Why Weight Initialization Matters

## 1. What Is Weight Initialization?

Weight initialization is the process of assigning initial values to a neural network's weights before training starts.

These starting values influence how signals and gradients flow through the network and can affect how easily the model learns.

## 2. Why Does Initialization Matter?

Poor initialization can contribute to three important problems:

- **Symmetry:** Neurons with identical initial weights can receive identical gradients and learn identical features.
- **Vanishing signals or gradients:** Values can become very small as they propagate through layers, making learning difficult.
- **Exploding signals or gradients:** Values can grow excessively large, making training unstable.

## 3. Why Not Initialize Every Weight to Zero?

If all weights in a layer start at zero, the neurons start identically. Under the same inputs, they produce identical outputs and receive identical gradients. Their updates therefore remain identical, so they do not learn distinct features.

This is the **symmetry problem**.

Zero biases are generally fine. The problem is initializing all weights identically, not setting biases to zero.

## 4. Why Random Initialization Needs the Right Scale

Random values help break symmetry, but randomness alone is not enough.

- Weights that are too small can cause signals or gradients to shrink.
- Weights that are too large can cause signals or gradients to grow excessively.
- A suitable scale helps keep signal propagation well behaved.

This motivates initialization methods that use layer dimensions and activation behavior to choose the scale.

**Key takeaway:** Initialization does not train the network by itself. It gives optimization a suitable starting point.

---

# Lesson 2 — Xavier Initialization

## 1. Purpose

Xavier initialization, also called Glorot initialization, chooses the initial weight scale using both the number of input and output units.

Its goal is to help maintain a reasonable scale for forward activations and backward gradients.

It is commonly used with `tanh` and other approximately linear-at-initialization activations. It is also a reasonable starting choice for Sigmoid output layers.

Let:
- `n_in`: number of input units (fan-in).
- `n_out`: number of output units (fan-out).

## 2. Xavier Uniform

Weights are sampled from a uniform distribution:

\[
W \sim U(-a,a)
\]

where

\[
a = \sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}
\]

**Example:** For a layer with 64 inputs and 32 outputs,

\[
a = \sqrt{\frac{6}{64+32}} = 0.25
\]

The weights are sampled from \(U(-0.25,0.25)\).

## 3. Xavier Normal

Weights are sampled from a normal distribution:

\[
W \sim \mathcal{N}\left(0,\frac{2}{n_{\text{in}}+n_{\text{out}}}\right)
\]

The second parameter here represents the variance. Therefore, the standard deviation is

\[
\sigma = \sqrt{\frac{2}{n_{\text{in}}+n_{\text{out}}}}
\]

Xavier Uniform and Xavier Normal use different distributions, but both use fan-in and fan-out to set the scale.

## 4. When to Use Xavier

Xavier is a common starting choice for:
- `tanh` hidden layers.
- Sigmoid output layers.
- Linear layers where Xavier's assumptions are suitable.

For ReLU hidden layers, He initialization is usually the more natural starting choice.

## 5. MyDL Implementation

In `layers/dense.py`, Xavier Uniform is implemented as:

```python
limit = np.sqrt(6 / (input_dim + output_dim))
self.W = np.random.uniform(
    -limit, limit,
    size=(input_dim, output_dim)
)
```

It is selected with:

```python
Dense(2, 4, init="xavier_uniform")
```

**Key takeaway:** Xavier uses both fan-in and fan-out to choose a weight scale intended to balance forward and backward signal propagation.

---

# Lesson 3 — He Initialization

## 1. Purpose

He initialization, also called Kaiming initialization, is designed especially for networks using ReLU activations.

ReLU is defined as

\[
\operatorname{ReLU}(x)=\max(0,x)
\]

It sets negative activations to zero. If incoming activations are approximately symmetric around zero, roughly half can be set to zero. He initialization accounts for this effect when choosing the weight scale.

## 2. He Normal

For a layer with `n_in` input units,

\[
W \sim \mathcal{N}\left(0,\frac{2}{n_{\text{in}}}\right)
\]

The variance is

\[
\operatorname{Var}(W)=\frac{2}{n_{\text{in}}}
\]

and the standard deviation is

\[
\sigma=\sqrt{\frac{2}{n_{\text{in}}}}
\]

**Example:** For 100 input units,

\[
\sigma=\sqrt{\frac{2}{100}}\approx 0.1414
\]

The variance is `0.02`, while the standard deviation is approximately `0.1414`. These are different quantities.

## 3. Why the Factor of 2?

ReLU removes negative activations. Under simplifying assumptions, using a weight variance of \(2/n_{\text{in}}\) helps compensate for the reduction and preserve activation scale through ReLU layers.

This is a useful initialization rule, not a guarantee that every model will train successfully.

## 4. MyDL Implementation

The Dense layer's He Normal implementation is:

```python
self.W = np.random.randn(
    input_dim, output_dim
) * np.sqrt(2 / input_dim)
```

It is selected with:

```python
Dense(2, 4, init="he")
```

The existing MyDL default is He Normal.

**Key takeaway:** He initialization adjusts the initial weight scale with ReLU's behavior in mind.

---

# Lesson 4 — Other Initialization Strategies and Practical Defaults

## 1. Zero Initialization

Initializing all weights in a layer to zero causes neurons in that layer to start identically. They receive identical gradients and remain identical during training, preventing them from learning distinct features.

Zero biases are generally fine; zeroing every weight is the issue.

## 2. Random Initialization Without Scale Control

Random initialization breaks symmetry, but its scale still matters:
- Very small weights can contribute to shrinking signals or gradients.
- Very large weights can contribute to excessively large signals or gradients.
- He and Xavier use layer dimensions to select a more principled scale.

## 3. Practical Starting Choices

| Layer / activation | Common starting choice |
|---|---|
| Dense hidden layer + ReLU | He |
| Dense hidden layer + Leaky ReLU | He is a common starting point |
| Dense hidden layer + tanh | Xavier |
| Dense output layer + Sigmoid | Xavier is a reasonable starting point |
| Biases | Usually initialized to zero |

These are guidelines, not universal laws. The architecture, activation, and task can affect what works best.

## 4. Framework Defaults

Frameworks provide default initialization methods so developers do not have to choose every weight manually. For example, PyTorch's `torch.nn.Linear` uses Kaiming Uniform initialization by default, with implementation-specific parameters. This is not identical to every common He-ReLU configuration.

## 5. MyDL Design Decision

MyDL currently supports:
- `init="he"` — He Normal.
- `init="xavier_uniform"` — Xavier Uniform.

These options are sufficient for the current learning framework. Additional initializers can be added when a meaningful experiment or model calls for them.

**Key takeaway:** Choose initialization based on the layer and activation rather than using identical weights or arbitrary unscaled random values.

---

# Lesson 5 — Experimental Comparison

## 1. Objective

Compare three initialization configurations on the same XOR task:
1. He Normal for both Dense layers.
2. Xavier Uniform for both Dense layers.
3. Mixed: He for the hidden Dense layer and Xavier Uniform for the output Dense layer.

The experiment used the same architecture, optimizer, training duration, and set of seeds for each configuration.

## 2. Experimental Setup

Dataset:

```python
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
], dtype=float)

y = np.array([[0], [1], [1], [0]], dtype=float)
```

Architecture:

```python
Dense(2, 4, init=...)
ReLU()
Dense(4, 1, init=...)
Sigmoid()
```

Other settings:
- Optimizer: Adam, learning rate `0.001`.
- Training epochs: `3000`.
- Seeds: `0` through `9` (10 runs per configuration).
- The first hidden-layer bias was set to `0.1`, matching the earlier XOR experiment.
- Success was counted when all four predictions were classified correctly using a threshold of `0.5`.

## 3. Results

| Metric | He | Xavier Uniform | Mixed |
|---|---:|---:|---:|
| Mean final loss | 0.159270 | 0.155335 | **0.115235** |
| Standard deviation of final loss | 0.202913 | 0.187390 | **0.159143** |
| Successful XOR runs | 8/10 | 7/10 | 8/10 |

Lower loss and lower loss variability are preferable for these metrics.

## 4. Observations

- The mixed strategy had the lowest mean final loss in these 10 runs.
- The mixed strategy also had the lowest standard deviation of final loss in this sample.
- He solved XOR in 8 of 10 runs; Xavier solved it in 7 of 10; mixed solved it in 8 of 10.
- Some runs failed to learn XOR fully. For example, He with seed 6 remained at predictions `[0.5, 0.5, 0.5, 0.5]`.
- Different random initial weights can lead the same model and optimizer to different outcomes.

## 5. Interpretation and Limitations

The mixed strategy is theoretically motivated: He is a natural choice for the ReLU hidden layer, while Xavier is a reasonable choice for the Sigmoid output layer. It performed best on average in this experiment, but it did not improve the success count over He alone.

This experiment does **not** establish that mixed initialization is universally superior:
- The network and dataset are tiny.
- Only 10 seeds were tested.
- The experiment changed initialization in both layers at once, so it does not isolate each layer's individual contribution.
- Initialization is only one factor influencing optimization.

**Key takeaway:** Theory guides initialization choices, while experiments help us evaluate their behavior in a particular setup. The results should be interpreted within the limits of the experiment.

---

# Chapter 8 — Consolidated Understanding

## Core Concepts

1. Initialization assigns starting values to weights before training.
2. Identical weight values can cause a symmetry problem: neurons may learn identical features.
3. Random initialization breaks symmetry, but the scale of the weights also matters.
4. Xavier uses fan-in and fan-out to choose its scale and is commonly used with tanh and other suitable activations.
5. He uses \(2/n_{\text{in}}\) as the variance for He Normal and is especially suited to ReLU layers.
6. Variance and standard deviation are different: the standard deviation is the square root of the variance.
7. Zero biases are generally fine; initializing every weight to zero is not.
8. He and Xavier are practical defaults, not guarantees of successful training.
9. The best choice should be informed by the architecture, activation functions, and experiments.

## MyDL Status

- `layers/dense.py` supports He Normal and Xavier Uniform.
- `tests/test_initialization.py` was created and the user reported that all tests passed.
- `experiments/compare_initializations.py` compares He, Xavier Uniform, and mixed initialization on XOR across 10 seeds.
- The mixed configuration had the lowest mean loss in this specific experiment, but the result is not a universal conclusion.

## Chapter Completion Checklist

- [x] Understand why initialization matters.
- [x] Learn Xavier Uniform and Xavier Normal formulas.
- [x] Learn He Normal and its connection to ReLU.
- [x] Implement He Normal and Xavier Uniform in MyDL.
- [x] Run initialization tests.
- [x] Compare He, Xavier Uniform, and mixed strategies experimentally.
- [ ] Run the complete test suite after final changes.
- [ ] Review Git status and commit the completed chapter.

## Final Takeaway

**Weight initialization gives optimization a suitable starting point.** Xavier and He choose weight scales according to layer dimensions and activation behavior. Neither guarantees that training will succeed, so implementation, testing, and controlled experiments remain essential.
