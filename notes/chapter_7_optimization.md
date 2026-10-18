
# Chapter 7 — Optimization

## Running Notes — Lessons 1–7

# Lesson 1 — Optimization Foundations

## 1. What Is Optimization?

Optimization is the process of finding parameter values that minimize a model's loss function.

In a neural network:

- Parameters are weights and biases.
- The loss function measures the difference between predictions and targets.
- Training adjusts the parameters to reduce the loss.

The objective is:

\[
\theta^* = \arg\min_\theta J(\theta)
\]

Where:
- \(\theta\) represents all trainable parameters.
- \(J(\theta)\) is the loss function.
- \(\theta^*\) represents parameters that minimize the loss.

## 2. The Role of Gradients

The gradient tells us how the loss changes with respect to the parameters.

\[
\nabla_\theta J(\theta)
\]

- Positive gradient: increasing the parameter locally increases the loss.
- Negative gradient: increasing the parameter locally decreases the loss.
- Gradient near zero: the loss is locally relatively flat with respect to that parameter.

The gradient indicates the direction of steepest increase. To minimize the loss, we generally move in the opposite direction.

## 3. Optimization vs. Backpropagation

Backpropagation calculates gradients using the chain rule.

An optimizer uses those gradients to update parameters.

**Backpropagation answers:** How should the loss change with each parameter?

**Optimization answers:** How should we change the parameters using that information?

## Key Takeaway

A neural network learns by repeatedly calculating gradients and updating its parameters to reduce loss.

---

# Lesson 2 — Gradient Descent and Its Derivation

## 1. Gradient Descent

Gradient Descent updates parameters in the direction opposite to the gradient.

\[
\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t)
\]

Where:
- \(\theta_t\): current parameters.
- \(\eta\): learning rate.
- \(\nabla_\theta J(\theta_t)\): current gradient.
- \(\theta_{t+1}\): updated parameters.

## 2. Why Subtract the Gradient?

For a small parameter change \(\Delta\theta\), a first-order approximation gives:

\[
J(\theta+\Delta\theta)
\approx J(\theta)+\nabla J(\theta)^T\Delta\theta
\]

Choosing

\[
\Delta\theta=-\eta\nabla J(\theta)
\]

gives

\[
J(\theta+\Delta\theta)
\approx J(\theta)-\eta\|\nabla J(\theta)\|^2
\]

For a sufficiently small positive learning rate, this predicts a decrease in loss when the gradient is nonzero.

This is the mathematical motivation for the Gradient Descent update.

## 3. Learning Rate

The learning rate controls the size of each update.

- Too small: learning can be very slow.
- Too large: updates may overshoot, oscillate, or diverge.
- Appropriate: updates can make steady progress toward a minimum.

## Key Takeaway

Gradient Descent uses the current gradient to determine the direction and magnitude of a parameter update.

---

# Lesson 3 — Batch, Stochastic, and Mini-Batch Gradient Descent

## 1. Batch Gradient Descent

Uses the entire training dataset to calculate a gradient before updating parameters.

\[
g_t = \frac{1}{N}\sum_{i=1}^{N}\nabla_\theta J_i(\theta_t)
\]

Advantages:
- Stable gradient estimates.
- Uses all training examples for each update.

Disadvantages:
- Expensive updates on large datasets.
- Requires processing the full dataset before each update.

## 2. Stochastic Gradient Descent (SGD)

Uses one randomly selected training example per update.

\[
\theta_{t+1}
=
\theta_t-\eta\nabla_\theta J_i(\theta_t)
\]

Advantages:
- Frequent, inexpensive updates.
- Useful for online and streaming learning.

Disadvantages:
- Noisy updates.
- Loss can fluctuate considerably.

## 3. Mini-Batch Gradient Descent

Uses a small batch of \(B\) examples per update.

\[
g_t=\frac{1}{B}\sum_{i\in\mathcal{B}_t}
\nabla_\theta J_i(\theta_t)
\]

It balances computational efficiency and gradient stability.

Mini-batch training is widely used in deep learning because it works well with vectorized operations and modern hardware.

## Key Takeaway

The three methods differ in how much data they use to estimate a gradient for each update. Mini-batch Gradient Descent is the common practical choice.

---

# Lesson 4 — Gradient Noise and Learning-Rate Stability

## 1. Why Gradients Can Be Noisy

Different training examples can produce different gradients.

A mini-batch gradient is an estimate of the gradient over the full dataset. Changing the batch changes the estimate.

This produces gradient noise, which can make training fluctuate.

## 2. The Learning-Rate Trade-Off

A large learning rate allows faster movement but can cause overshooting.

A small learning rate produces more conservative updates but can make progress slow.

With noisy gradients, an excessively large learning rate can amplify fluctuations.

## 3. Why Better Optimizers Are Needed

Basic SGD reacts directly to the current gradient.

It does not explicitly remember previous update directions or adapt the learning rate independently for each parameter.

This motivates optimizers that use information from previous gradients.

The next methods improve optimization in different ways:

- Momentum: incorporates a running velocity.
- NAG: evaluates gradients at a look-ahead position.
- AdaGrad: adapts learning rates using accumulated squared gradients.

## Key Takeaway

Optimization is not just about following gradients; it is also about controlling how updates behave over time.

---

# Lesson 5 — Momentum

## 1. The Problem with Plain SGD

SGD can oscillate in directions where gradients change sign while making slow progress in a consistent direction.

It treats each gradient independently when calculating the update.

Momentum introduces a velocity that carries information from previous gradients.

## 2. Momentum Equations

Using the unscaled-velocity convention:

\[
v_t=\beta v_{t-1}+g_t
\]

\[
\theta_{t+1}=\theta_t-\eta v_t
\]

Where:
- \(g_t=\nabla_\theta J(\theta_t)\).
- \(v_t\): accumulated gradient direction.
- \(\beta\): momentum coefficient.
- \(\eta\): learning rate.

A common starting value is \(\beta=0.9\).

## 3. Intuition

The velocity combines the current gradient with a fraction of the previous velocity.

- Consistent gradients reinforce one another.
- Gradients that alternate in direction can partially cancel.
- The optimizer develops a form of directional persistence.

Momentum is not simply multiplying the current gradient by a constant. It maintains state across updates.

## 4. Implementation in MyDL

Implemented `optimizers/momentum.py`.

The optimizer maintains velocity state for trainable parameters and updates weights and biases using their gradients.

The velocity must persist between calls to `step()`; resetting it every iteration would eliminate the momentum effect.

## 5. XOR Experiment

Compared SGD and Momentum on the XOR dataset.

| Epoch | SGD loss | Momentum loss |
|---:|---:|---:|
| 1 | 0.832189 | 0.832189 |
| 100 | 0.693495 | 0.338628 |
| 500 | 0.693150 | 0.005079 |
| 1000 | 0.693147 | 0.002098 |
| 3000 | 0.693147 | 0.000597 |

SGD remained near a loss of 0.693147 and predicted approximately 0.5 for every input.

Momentum learned the XOR mapping successfully in this experiment.

## Key Takeaway

Momentum uses a running velocity to accumulate consistent gradient directions and can substantially improve optimization over plain SGD.

---

# Lesson 6 — Nesterov Accelerated Gradient (NAG)

## 1. The Idea

Momentum uses past gradients to build velocity.

NAG improves this approach by calculating the gradient at a look-ahead position, rather than only at the current parameters.

This gives the optimizer information about the loss landscape in the direction it is about to move.

## 2. Equations

Using the unscaled-velocity convention:

\[
\theta_{\text{lookahead}}=\theta_t-\eta\beta v_{t-1}
\]

Calculate the gradient at the look-ahead position:

\[
g_t=\nabla_\theta J(\theta_{\text{lookahead}})
\]

Update the velocity:

\[
v_t=\beta v_{t-1}+g_t
\]

Update the parameters:

\[
\theta_{t+1}=\theta_t-\eta v_t
\]

The precise implementation must be consistent with this chosen velocity convention.

## 3. Why a Look-Ahead Gradient?

Momentum extrapolates using its accumulated velocity.

NAG evaluates the gradient at the anticipated position, allowing the new gradient to reflect what the optimizer encounters ahead.

This can help correct the direction of travel before the optimizer moves too far.

## 4. Implementation in MyDL

Implemented `optimizers/nesterov.py`.

Because NAG requires gradients at a different parameter position, the implementation uses a `gradient_fn` callback to evaluate gradients at the look-ahead parameters.

The callback is essential to this implementation; simply applying Momentum's update formula would not implement NAG.

## 5. XOR Experiment

| Epoch | SGD loss | Momentum loss | NAG loss |
|---:|---:|---:|---:|
| 1 | 0.832189 | 0.832189 | 0.832189 |
| 100 | 0.693495 | 0.338628 | 0.271941 |
| 500 | 0.693150 | 0.005079 | 0.002817 |
| 1000 | 0.693147 | 0.002098 | 0.001049 |
| 3000 | 0.693147 | 0.000597 | 0.000262 |

NAG achieved the lowest final loss in this particular experiment.

This is an experimental result, not a guarantee that NAG always outperforms Momentum.

## Key Takeaway

Momentum uses accumulated velocity. NAG uses accumulated velocity while evaluating the gradient at a look-ahead position.

---

# Lesson 7 — AdaGrad

## 1. Motivation

Momentum and NAG modify how gradients influence update direction.

AdaGrad takes a different approach: it adapts the learning rate separately for each parameter according to the history of its gradients.

A parameter that repeatedly receives large gradients accumulates a larger squared-gradient total and consequently receives smaller updates. A parameter with smaller accumulated gradients retains a larger effective learning rate.

## 2. Accumulating Squared Gradients

Let the gradient at step \(t\) be:

\[
g_t=\nabla_\theta J(\theta_t)
\]

AdaGrad maintains an accumulator:

\[
G_t=G_{t-1}+g_t^2
\]

Equivalently,

\[
G_t=\sum_{i=0}^{t}g_i^2
\]

The square is elementwise. Each parameter has its own accumulated squared-gradient value.

**Important:** AdaGrad accumulates squared gradients, not squared loss values.

## 3. Parameter Update

The AdaGrad update is:

\[
\theta_{t+1}
=
\theta_t-
\frac{\eta}{\sqrt{G_t}+\epsilon}g_t
\]

Where:
- \(\eta\): base learning rate.
- \(G_t\): accumulated squared gradients.
- \(\epsilon\): small positive constant preventing division by zero.

In our MyDL implementation, \(\epsilon=10^{-8}\) by default.

The effective learning rate for each parameter is:

\[
\eta_{t,\text{effective}}
=
\frac{\eta}{\sqrt{G_t}+\epsilon}
\]

## 4. Intuition

AdaGrad adapts the update size independently for each parameter.

- Large accumulated squared gradients produce smaller effective learning rates.
- Small accumulated squared gradients produce larger effective learning rates.
- The accumulator preserves the entire history of squared gradients.

Unlike Momentum and NAG, AdaGrad's defining feature is per-parameter learning-rate adaptation.

## 5. Numerical Example

Suppose:

\[
\eta=0.1,\qquad G_t=4,\qquad g_t=2
\]

Ignoring the negligible effect of epsilon:

\[
\eta_{\text{effective}}=\frac{0.1}{\sqrt{4}}=0.05
\]

The parameter update is:

\[
\Delta\theta=-0.05(2)=-0.1
\]

The parameter decreases by \(0.1\).

If the accumulated squared-gradient value becomes larger, the effective learning rate decreases.

## 6. Implementation in MyDL

Implemented `optimizers/adagrad.py`.

The optimizer maintains separate accumulators for:
- Dense-layer weights (`W`).
- Dense-layer biases (`b`).

For each trainable layer:

\[
G_W \leftarrow G_W+(dW)^2
\]

\[
G_b \leftarrow G_b+(db)^2
\]

Then it updates the parameters using the corresponding accumulators.

Important implementation details:
- Accumulators initialize to zero.
- Optimizer state persists across training steps.
- Weight and bias accumulators have the same shapes as their respective parameters.
- Non-trainable layers are skipped.
- State is aligned with model-layer indices so that activation layers do not cause the wrong accumulator to be associated with a Dense layer.

## 7. Testing

Created `tests/test_adagrad.py`.

All four tests passed, checking:
1. Accumulator values are updated correctly.
2. Parameters receive the expected updates.
3. Accumulator state persists across successive steps.
4. State remains correctly aligned when activation layers appear between Dense layers.

These tests verify both the mathematical behavior and the implementation's handling of model structure.

## 8. Experiment: SGD vs Momentum vs NAG vs AdaGrad

Compared all four optimizers on the XOR dataset using the same model architecture and initialization.

The experiment used a learning rate of \(0.1\), with \(\beta=0.9\) for Momentum and NAG.

### Loss comparison

| Epoch | SGD | Momentum | NAG | AdaGrad |
|---:|---:|---:|---:|---:|
| 1 | 0.832189 | 0.832189 | 0.832189 | 0.832189 |
| 100 | 0.693495 | 0.338628 | 0.271941 | 0.440902 |
| 500 | 0.693150 | 0.005079 | 0.002817 | 0.054962 |
| 1000 | 0.693147 | 0.002098 | 0.001049 | 0.021343 |
| 2000 | 0.693147 | 0.000938 | 0.000430 | 0.008874 |
| 3000 | 0.693147 | 0.000597 | 0.000262 | 0.005446 |

### Final predictions

| Input | Target | SGD | Momentum | NAG | AdaGrad |
|---|---:|---:|---:|---:|---:|
| [0, 0] | 0 | 0.500000 | 0.001734 | 0.000418 | 0.012910 |
| [0, 1] | 1 | 0.500000 | 0.999759 | 0.999771 | 0.996974 |
| [1, 0] | 1 | 0.500000 | 0.999759 | 0.999768 | 0.997002 |
| [1, 1] | 0 | 0.500000 | 0.000169 | 0.000167 | 0.002746 |

### Interpretation

- SGD remained near its initial decision state and failed to learn XOR.
- Momentum and NAG learned XOR successfully.
- AdaGrad also learned XOR, achieving a final loss of \(0.005446\).
- NAG achieved the lowest final loss in this run.
- AdaGrad performed well, but its convergence was slower than Momentum and NAG in this particular experiment.

These results describe this specific model, initialization, learning rate, and training run. They do not establish a universal optimizer ranking.

## 9. Effective Learning-Rate Diagnostics

After training, we inspected the effective learning rates derived from AdaGrad's accumulated squared gradients.

Parameters with zero or negligible gradient history were excluded from the reported ranges to avoid misleading values caused by division by epsilon alone.

| Layer | Parameter | Effective learning-rate range |
|---|---|---:|
| First Dense | Weights | 0.13204009–0.66141430 |
| First Dense | Biases | 0.07508955–1.67869677 |
| Output Dense | Weights | 0.08527183–8.24960259 |
| Output Dense | Biases | 0.15439028 |

The ranges differ because individual parameters accumulate different squared-gradient histories.

A parameter with a larger accumulator receives a smaller effective learning rate. A parameter with a smaller accumulator can retain a larger one.

The effective learning rate is not the same as the actual parameter update: the update also depends on the current gradient.

## 10. AdaGrad's Limitation

AdaGrad's accumulator grows monotonically:

\[
G_t=G_{t-1}+g_t^2
\]

Because squared gradients are nonnegative, the accumulator never decreases.

Consequently,

\[
\eta_{t,\text{effective}}
=
\frac{\eta}{\sqrt{G_t}+\epsilon}
\]

generally shrinks as training progresses.

This can eventually make parameter updates too small, slowing further learning.

AdaGrad's permanent accumulation is useful for adapting learning rates, but it can become a limitation during long training runs.

## 11. Connection to RMSProp

RMSProp addresses the ever-growing accumulator by replacing the permanent sum with an exponentially weighted moving average of squared gradients:

\[
v_t=\beta v_{t-1}+(1-\beta)g_t^2
\]

This allows older gradients to lose influence over time.

The corresponding parameter update is:

\[
\theta_{t+1}
=
\theta_t-
\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
\]

The key distinction:

- **AdaGrad:** accumulates squared gradients indefinitely.
- **RMSProp:** tracks a moving average of squared gradients.

This is the conceptual transition from AdaGrad to RMSProp.

## Key Takeaways

1. AdaGrad adapts the learning rate separately for every parameter.
2. It accumulates squared gradients, not squared loss values.
3. Its accumulator state must persist across training steps.
4. The effective learning rate decreases as the accumulated squared-gradient value grows.
5. Permanent accumulation can make updates excessively small.
6. RMSProp addresses this limitation by using an exponentially weighted moving average.

---

## Lesson 8 — RMSProp

### 1. Why RMSProp?

AdaGrad adapts the learning rate for each parameter using the accumulated squared gradients:

\[
G_t = G_{t-1} + g_t^2
\]

Its problem is that \(G_t\) only increases. Over time, the denominator can become very large, making effective learning rates extremely small and slowing learning.

**RMSProp addresses this by replacing permanent accumulation with an exponential moving average of squared gradients.**

### 2. Core equations

Let \(g_t\) be the gradient of a parameter at step \(t\).

**Step 1: Update the moving average**

\[
v_t = \beta v_{t-1} + (1-\beta)g_t^2
\]

**Step 2: Update the parameter**

\[
\theta_{t+1}
=
\theta_t -
\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
\]

Where:

- \(\theta_t\): current parameter.
- \(g_t\): current gradient.
- \(v_t\): moving average of squared gradients.
- \(\beta\): controls how much past squared gradients are remembered.
- \(\eta\): base learning rate.
- \(\epsilon\): small constant for numerical stability.

In our implementation, the default values are:

- Learning rate: `0.001`
- Beta: `0.9`
- Epsilon: `1e-8`

### 3. Understanding the moving average

Suppose:

\[
v_{t-1}=10,\quad g_t^2=4,\quad \beta=0.9
\]

Then:

\[
v_t=0.9(10)+0.1(4)=9.4
\]

If the next squared gradient is \(1\):

\[
v_{t+1}=0.9(9.4)+0.1(1)=8.56
\]

Unlike AdaGrad's accumulated sum, RMSProp's moving average can increase or decrease.

- Larger \(\beta\): longer memory; smoother changes.
- Smaller \(\beta\): shorter memory; responds more strongly to recent gradients.

### 4. How RMSProp adapts learning rates

The effective learning rate for each parameter is approximately:

\[
\eta_{\text{effective}}
=
\frac{\eta}{\sqrt{v_t}+\epsilon}
\]

A parameter with a large recent squared-gradient average receives a smaller update for the same current gradient. A parameter with a smaller average receives a larger update.

This adaptation happens elementwise, independently for each weight and bias.

### 5. AdaGrad vs. RMSProp

| Property | AdaGrad | RMSProp |
|---|---|---|
| Gradient history | Cumulative sum | Exponential moving average |
| State update | \(G_t=G_{t-1}+g_t^2\) | \(v_t=\beta v_{t-1}+(1-\beta)g_t^2\) |
| Can its state decrease? | No | Yes |
| Long-term behavior | Learning rates can shrink excessively | Can retain useful update sizes |
| Main limitation addressed | — | AdaGrad's diminishing effective learning rates |

### 6. Implementation in MyDL

File: `optimizers/rmsprop.py`

Our `RMSProp` optimizer:

1. Maintains separate moving-average arrays for each trainable layer's weights and biases.
2. Initializes those arrays to zero.
3. Updates the moving averages using squared gradients.
4. Scales each gradient by its corresponding moving average.
5. Updates weights and biases in place.
6. Preserves optimizer state between training steps.
7. Skips activation layers while keeping optimizer-state indices aligned with model-layer indices.

The optimizer follows the same general interface as our existing optimizers:

```python
optimizer = RMSProp(learning_rate=0.001, beta=0.9)
optimizer.step(model)
```

### 7. Testing

File: `tests/test_rmsprop.py`

Four dedicated tests passed:

1. Moving averages are updated correctly.
2. Parameters are updated using the RMSProp equation.
3. Optimizer state persists between steps.
4. Optimizer state remains correctly aligned when activation layers are present.

The complete project regression suite also passed, confirming that the addition did not break existing components.

### 8. XOR experiment

We compared RMSProp against SGD, Momentum, NAG and AdaGrad using the same XOR dataset and model initialization.

For RMSProp, the learning-rate experiments produced the following results:

| Learning rate | Loss at epoch 3,000 | Observation |
|---:|---:|---|
| `0.1` | Approximately `0.477596` | Stalled; failed to learn XOR correctly |
| `0.01` | Displayed as `0.000000` | Learned XOR successfully |
| `0.001` | Approximately `0.085087` | Still learning; had not converged as closely |

At a learning rate of `0.01`, predictions rounded to six decimal places were:

| Input | Expected output | Prediction |
|---|---:|---:|
| `[0, 0]` | 0 | `0.000000` |
| `[0, 1]` | 1 | `1.000000` |
| `[1, 0]` | 1 | `1.000000` |
| `[1, 1]` | 0 | `0.000000` |

The displayed zero loss and predictions are rounded values, not proof that the underlying loss is exactly zero.

### 9. What the experiment teaches us

- Adaptive optimizers still require sensible hyperparameter choices.
- A learning rate that is too large can cause poor or stalled learning.
- A smaller learning rate may make progress too slowly within a fixed training budget.
- RMSProp successfully learned XOR with our chosen configuration.
- This single experiment does not establish a universal ranking of optimizers. Results depend on the model, initialization, dataset and hyperparameters.

### 10. Connection to the next optimizer

RMSProp adapts updates using a moving average of **squared gradients**, which estimates the recent scale of gradients.

Momentum instead tracks a moving average of **gradients**, helping updates retain directional consistency.

Adam combines both ideas:

- First moment: moving average of gradients.
- Second moment: moving average of squared gradients.

This gives us the conceptual foundation for the next optimizer: **Adam**.

### Lesson 8 — Final takeaway

RMSProp replaces AdaGrad's ever-growing squared-gradient sum with an exponential moving average. This allows it to adapt each parameter's effective learning rate while avoiding AdaGrad's tendency to shrink learning rates indefinitely.

# Chapter 7 — Consolidated Understanding

The optimization methods studied so far address different aspects of gradient-based learning.

| Method | Main idea |
|---|---|
| Gradient Descent | Move opposite to the gradient |
| Batch / SGD / Mini-batch | Change how gradients are estimated from data |
| Momentum | Accumulate a running velocity |
| NAG | Evaluate gradients at a look-ahead position |
| AdaGrad | Adapt each parameter's learning rate using accumulated squared gradients |
| RMSProp | Adapt learning rates using a moving average of squared gradients |

The central lesson is that optimizers differ in how they use current gradients and historical information to determine parameter updates.


## Lesson 9 — Adam (Adaptive Moment Estimation)

### 1. Why Adam?

We have implemented several optimizers:

- SGD updates parameters using the current gradient.
- Momentum tracks a moving average of gradients to retain directional information.
- NAG evaluates gradients at a look-ahead position.
- AdaGrad adapts learning rates using accumulated squared gradients.
- RMSProp adapts learning rates using an exponential moving average of squared gradients.

Adam combines two key ideas:

1. Momentum-like directional memory.
2. RMSProp-like adaptive update scaling.

It also introduces **bias correction** to compensate for the initial zero values of its moving averages.

Adam maintains two states for each trainable parameter: a first moment and a second moment.

### 2. First Moment — Moving Average of Gradients

The first moment is defined as:

\[
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
\]

Where:

- \(g_t\): current gradient.
- \(m_t\): exponential moving average of gradients.
- \(\beta_1\): decay rate controlling the memory of previous gradients.

The first moment preserves gradient signs and therefore contains directional information.

It plays a role similar to Momentum by smoothing fluctuations in gradients and retaining information from previous steps.

A common default is:

\[
\beta_1=0.9
\]

### 3. Second Moment — Moving Average of Squared Gradients

The second moment is defined as:

\[
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
\]

Where:

- \(v_t\): exponential moving average of squared gradients.
- \(\beta_2\): decay rate controlling how much historical squared-gradient information is retained.

The gradient is squared elementwise. Consequently, the second moment tracks magnitude rather than gradient direction.

This is similar to RMSProp, which uses a moving average of squared gradients to adapt parameter update sizes.

A common default is:

\[
\beta_2=0.999
\]

A smaller \(\beta_2\) gives more weight to recent squared gradients, while a larger value retains a longer history.

### 4. Why Bias Correction Is Necessary

Adam initializes both moment estimates to zero:

\[
m_0=0,\qquad v_0=0
\]

During the initial steps, these zero initializations bias the moving averages toward zero.

Adam corrects this initialization bias using:

\[
\hat m_t=\frac{m_t}{1-\beta_1^t}
\]

\[
\hat v_t=\frac{v_t}{1-\beta_2^t}
\]

The corrected estimates are used in the parameter update.

#### Numerical example

Suppose:

\[
g_1=4,\quad \beta_1=0.9,\quad \beta_2=0.999
\]

Initially:

\[
m_0=0,\qquad v_0=0
\]

First moment:

\[
m_1=0.9(0)+0.1(4)=0.4
\]

Second moment:

\[
v_1=0.999(0)+0.001(4^2)=0.016
\]

Apply bias correction:

\[
\hat m_1=\frac{0.4}{1-0.9}=4
\]

\[
\hat v_1=\frac{0.016}{1-0.999}=16
\]

At the first step, the corrected estimates recover the current gradient and its square.

Bias correction compensates for initialization bias; it does not mean the moving averages will equal the current gradient and its square at every later step.

### 5. Complete Adam Update

The parameter update is:

\[
\boxed{
\theta_{t+1}
=
\theta_t-
\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
}
\]

Where:

- \(\theta_t\): current parameter.
- \(\eta\): base learning rate.
- \(\hat m_t\): bias-corrected first moment.
- \(\hat v_t\): bias-corrected second moment.
- \(\epsilon\): small constant for numerical stability.

The square root and division are applied elementwise.

#### Update example

Suppose:

\[
\theta_1=10,\quad \eta=0.1
\]

and:

\[
\hat m_1=4,\qquad \hat v_1=16
\]

Ignoring \(\epsilon\) for this hand calculation:

\[
\theta_2=10-0.1\frac{4}{\sqrt{16}}
\]

\[
\theta_2=10-0.1=\boxed{9.9}
\]

The parameter decreases because the gradient is positive.

The update magnitude is not always equal to the learning rate. It depends on the ratio of the corrected first moment to the square root of the corrected second moment.

### 6. Adam Algorithm

For each optimizer step:

1. Calculate the gradients using backpropagation.
2. Increment the timestep \(t\).
3. Update the first moment using the current gradients.
4. Update the second moment using squared gradients.
5. Apply bias correction to both moments.
6. Update weights and biases using the corrected estimates.

Adam maintains separate moment arrays for each trainable parameter.

The optimizer state must persist between steps. Resetting the moments during training would discard the history that Adam uses to adapt its updates.

### 7. Implementation in MyDL

Files:

- `optimizers/adam.py`
- `tests/test_adam.py`

Our implementation follows the same general interface as AdaGrad and RMSProp.

```python
optimizer = Adam(
    learning_rate=0.001,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8,
)

optimizer.step(model)
```

The implementation maintains:

- `first_moments`: moving averages of gradients.
- `second_moments`: moving averages of squared gradients.
- `t`: global optimizer timestep for bias correction.

Each trainable layer stores separate moment arrays for its weights and biases. Activation layers are skipped while optimizer-state indices remain aligned with model-layer indices.

#### Tests

All four dedicated Adam tests passed:

1. First and second moments are updated correctly.
2. Bias correction and parameter updates are correct.
3. Optimizer state persists between steps.
4. Optimizer state aligns correctly with activation layers.

The full project regression suite also passed, confirming that Adam's addition did not break existing components.

### 8. XOR Experiment

We evaluated Adam on the XOR dataset using the same model-building procedure, initialization, training loop and 3,000 epochs used for the other optimizers.

The dataset is:

| Input | Target |
|---|---:|
| `[0, 0]` | 0 |
| `[0, 1]` | 1 |
| `[1, 0]` | 1 |
| `[1, 1]` | 0 |

#### Experiment A — Default second-moment decay

Configuration:

- Learning rate: `0.01`
- \(\beta_1=0.9\)
- \(\beta_2=0.999\)
- \(\epsilon=10^{-8}\)

| Epoch | Loss |
|---:|---:|
| 1 | 0.832189 |
| 100 | 0.668011 |
| 500 | 0.048795 |
| 1,000 | 0.009556 |
| 2,000 | 0.002226 |
| 3,000 | 0.000901 |

Final predictions, rounded to six decimal places:

| Input | Prediction |
|---|---:|
| `[0, 0]` | 0.002634 |
| `[0, 1]` | 0.999669 |
| `[1, 0]` | 0.999664 |
| `[1, 1]` | 0.000298 |

Adam learned the XOR function successfully.

#### Experiment B — Lower second-moment decay

We changed only \(\beta_2\), retaining the same learning rate and \(\beta_1\).

Configuration:

- Learning rate: `0.01`
- \(\beta_1=0.9\)
- \(\beta_2=0.99\)
- \(\epsilon=10^{-8}\)

| Epoch | Loss |
|---:|---:|
| 1 | 0.832189 |
| 100 | 0.663918 |
| 500 | 0.037078 |
| 1,000 | 0.002379 |
| 2,000 | 0.000026 |
| 3,000 | Displayed as 0.000000 |

Final predictions, rounded to six decimal places:

| Input | Prediction |
|---|---:|
| `[0, 0]` | 0.000001 |
| `[0, 1]` | 1.000000 |
| `[1, 0]` | 1.000000 |
| `[1, 1]` | 0.000000 |

The second configuration also learned XOR successfully, with a lower displayed loss at the selected epochs.

The displayed loss of `0.000000` is rounded to six decimal places; it does not establish that the underlying loss is exactly zero.

### 9. What the Experiment Teaches Us

Changing \(\beta_2\) from `0.999` to `0.99`, while keeping the learning rate at `0.01` and \(\beta_1\) at `0.9`, improved convergence in our experiment.

A smaller \(\beta_2\) makes the second-moment estimate more responsive to recent squared gradients. This can change the effective update scale and improve convergence for a particular optimization problem.

However:

- A smaller \(\beta_2\) is not universally better.
- Adam's performance depends on the model, initialization, dataset and hyperparameters.
- The fastest optimizer in one experiment is not necessarily the best optimizer for every task.
- A meaningful comparison requires keeping other experimental conditions fixed when testing a single hyperparameter.

### 10. Comparison with Previous Optimizers

| Optimizer | Main mechanism |
|---|---|
| SGD | Current gradient |
| Momentum | Moving average of gradients |
| NAG | Look-ahead gradient with momentum |
| AdaGrad | Accumulated squared gradients |
| RMSProp | Moving average of squared gradients |
| Adam | Moving averages of gradients and squared gradients, plus bias correction |

Adam combines directional information from its first moment with adaptive update scaling from its second moment.

### 11. Connection to AdamW

Adam's standard update adapts each parameter update using its moment estimates.

AdamW addresses a separate concern: how weight decay is applied when using an adaptive optimizer.

In AdamW, weight decay is decoupled from Adam's gradient-based update. This distinction matters because applying L2 regularization through the gradient is not generally equivalent to applying ordinary weight decay with an adaptive optimizer.

The next lesson will investigate this difference and implement AdamW in MyDL.

### Lesson 9 — Final Takeaway

Adam combines Momentum-like gradient averaging, RMSProp-like squared-gradient averaging and bias correction.

Its update adapts individual parameter updates using both directional and magnitude information. Our MyDL implementation passed its dedicated tests and the full regression suite, and our XOR experiment demonstrated successful learning with both tested configurations.


---

# Lesson 10: AdamW — Decoupled Weight Decay

## 1. Why Regularization?

A neural network can overfit: it may fit training data extremely well but perform poorly on unseen data.

Regularization introduces a constraint or penalty to discourage undesirable model behavior and potentially improve generalization.

Regularization does not guarantee better generalization. Its effectiveness depends on the model, dataset, and regularization strength.

## 2. L2 Regularization

L2 regularization adds a penalty on the squared magnitudes of model parameters to the data-loss objective.

\[
J(\theta)=L_{\text{data}}(\theta)+\frac{\lambda}{2}\|\theta\|_2^2
\]

Equivalently,

\[
J(\theta)=L_{\text{data}}(\theta)+\frac{\lambda}{2}\sum_i\theta_i^2
\]

Where:
- \(L_{\text{data}}\): loss calculated from predictions and targets.
- \(\theta\): model parameters.
- \(\lambda\): regularization strength.
- \(\|\theta\|_2^2\): sum of squared parameter values.

The gradient becomes:

\[
\nabla J(\theta)=\nabla L_{\text{data}}(\theta)+\lambda\theta
\]

The penalty discourages unnecessarily large parameter values. This can encourage less sensitive solutions, although large weights do not automatically imply overfitting.

### Effect of lambda

- \(\lambda=0\): no regularization penalty.
- Small \(\lambda\): weak regularization.
- Large \(\lambda\): stronger regularization, which can cause underfitting if excessive.

## 3. Weight Decay

Weight decay directly shrinks parameters during optimization.

For SGD with learning rate \(\eta\), applying the L2 gradient gives:

\[
\theta_{t+1}
=\theta_t-\eta(g_t+\lambda\theta_t)
\]

Rearranging:

\[
\theta_{t+1}
=(1-\eta\lambda)\theta_t-\eta g_t
\]

This shows that the update contains two effects:

1. Gradient-based update: \(-\eta g_t\)
2. Weight decay: multiplication by \(1-\eta\lambda\)

For plain SGD under this formulation, L2 regularization and weight decay are equivalent.

For adaptive optimizers such as Adam, the equivalence generally does not hold in the same way because the regularization gradient is transformed by the adaptive update.

## 4. Why Adam + L2 Differs from AdamW

### Adam with L2 regularization

The gradient supplied to Adam is:

\[
g'_t=g_t+\lambda\theta_t
\]

Adam uses this combined gradient to update both moment estimates:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g'_t
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)(g'_t)^2
\]

Therefore, the regularization term affects Adam's adaptive scaling.

### AdamW: Decoupled Weight Decay

AdamW keeps the moment calculations based on the data-loss gradient \(g_t\) alone.

Its first and second moments are:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\]

Bias correction remains unchanged:

\[
\hat m_t=\frac{m_t}{1-\beta_1^t}
\]

\[
\hat v_t=\frac{v_t}{1-\beta_2^t}
\]

The AdamW parameter update is:

\[
\boxed{
\theta_{t+1}
=(1-\eta\lambda)\theta_t
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
}
\]

The two operations are separated:

- Adam's adaptive update uses the data-loss gradient.
- Weight decay independently shrinks the weights.

AdamW is not guaranteed to outperform Adam on every task. Its key distinction is the decoupling of weight decay from adaptive moment calculations.

## 5. Numerical Example

Suppose:

- Current weight: \(\theta_t=10\)
- Learning rate: \(\eta=0.01\)
- Weight decay: \(\lambda=0.1\)
- Adam's adaptive update subtracts \(0.02\)

The decay factor is:

\[
1-\eta\lambda=1-(0.01)(0.1)=0.999
\]

After decay:

\[
10(0.999)=9.99
\]

After the adaptive update:

\[
\theta_{t+1}=9.99-0.02=\boxed{9.97}
\]

## 6. MyDL Implementation

File: `optimizers/adamw.py`

The AdamW implementation maintains:

- First-moment estimates for weights and biases.
- Second-moment estimates for weights and biases.
- A time step \(t\) for bias correction.
- A configurable weight-decay coefficient.

The update sequence is:

1. Update first moments using raw gradients.
2. Update second moments using squared raw gradients.
3. Apply bias correction.
4. Shrink weights using the decoupled decay factor.
5. Apply Adam's adaptive gradient update.

Our implementation decays `layer.W` but not `layer.b`, following a common convention in neural-network optimizers.

The decay operation is:

```python
layer.W *= 1 - self.learning_rate * self.weight_decay
```

The moment estimates do not include a weight-decay gradient.

## 7. Unit Tests

File: `tests/test_adamw.py`

Four tests passed:

1. First- and second-moment updates.
2. Weight decay affects weights but not biases.
3. Weight-decay terms are excluded from the moment estimates.
4. Optimizer state persists across steps.

The tests initially exposed incorrect assumptions about the framework's constructor and parameter shapes. After aligning the tests with MyDL's actual `Sequential` and `Dense` interfaces, all four passed.

The full regression suite also passed.

## 8. Experiment: Adam vs AdamW on XOR

File: `experiments/compare_sgd_momentum.py`

The experiment compares SGD, Momentum, NAG, AdaGrad, RMSProp, Adam, and AdamW on the XOR dataset.

Adam configuration:

- Learning rate: 0.01
- Beta 1: 0.9
- Beta 2: 0.99
- Epsilon: \(10^{-8}\)

AdamW uses the same hyperparameters, with weight decay set to 0.01.

Both models start with identical parameters, use the same network architecture, and train for 3,000 epochs.

### Results

| Epoch | Adam loss | AdamW loss |
|---:|---:|---:|
| 1 | 0.832189 | 0.832189 |
| 100 | 0.663918 | 0.663926 |
| 500 | 0.037078 | 0.038730 |
| 1,000 | 0.002379 | 0.002566 |
| 2,000 | 0.000026 | 0.000028 |
| 3,000 | 0.00000037 | 0.00000038 |

Both optimizers learned XOR successfully.

AdamW had a slightly higher final training loss in this run. Its parameter values and optimization trajectory differed because of the additional weight-decay operation.

This does not establish that Adam generalizes better. XOR has only four examples, and the experiment measures training fit rather than performance on unseen data.

### Experimental conclusion

- Adam and AdamW can both optimize the XOR task successfully.
- Decoupled weight decay changes the parameter trajectory.
- A tiny training task is insufficient to determine which optimizer generalizes better.
- Weight-decay strength should be evaluated on a suitable validation dataset for meaningful generalization comparisons.

## 9. Key Takeaways

1. Regularization can discourage overfitting but does not guarantee improved generalization.
2. L2 regularization adds a squared-parameter penalty to the loss objective.
3. Weight decay shrinks parameters independently of the data-loss gradient update.
4. For plain SGD, L2 regularization and weight decay are equivalent under the formulation used here.
5. In ordinary Adam with L2, the penalty gradient influences both moment estimates.
6. AdamW decouples weight decay from Adam's adaptive moment calculations.
7. Our implementation applies decay to weights but not biases.
8. Unit tests and the full regression suite passed.
9. The XOR experiment confirmed that AdamW works, but did not demonstrate a generalization advantage.

---

# Lesson 11 — Learning-Rate Schedules

## 1. Why Learning-Rate Schedules?

The learning rate controls the size of parameter updates during training. A fixed learning rate can work well, but the optimal update size may change as training progresses.

- Early in training, larger updates can help the model learn quickly.
- Later in training, smaller updates can help refine the learned parameters.
- An excessively small learning rate can slow or stall learning.
- An excessively large learning rate can cause unstable updates or prevent convergence.

A **learning-rate schedule** changes the learning rate according to a predefined function of training time.

### Learning-rate schedules vs. adaptive optimizers

These solve different problems.

- **Adaptive optimizers** such as AdaGrad, RMSProp, Adam, and AdamW adjust effective parameter updates using gradient history.
- **Learning-rate schedules** change the base learning rate over training steps or epochs.

For AdamW, the update can be represented as:

\[
\theta_{t+1}
=
\theta_t
-
\eta_t
\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
-
\eta_t\lambda\theta_t
\]

Here, \(\eta_t\) is the scheduled learning rate, while the moment estimates determine Adam's adaptive scaling. The final term represents decoupled weight decay for parameters subject to decay.

Therefore, schedules can be combined with optimizers rather than replacing them.

## 2. Types of Learning-Rate Schedules

### 2.1 Step Decay

Step decay reduces the learning rate by a fixed multiplicative factor after every specified number of training steps.

\[
\eta_t=\eta_0\gamma^{\lfloor t/s\rfloor}
\]

Where:

- \(\eta_0\): initial learning rate.
- \(\gamma\): decay factor, with \(0<\gamma<1\).
- \(s\): interval between reductions.
- \(t\): current training step.
- \(\lfloor t/s\rfloor\): number of decay boundaries crossed.

**Example**

Let:

\[
\eta_0=0.1,\quad \gamma=0.5,\quad s=100
\]

| Steps | Learning rate |
|---|---:|
| 0–99 | 0.1 |
| 100–199 | 0.05 |
| 200–299 | 0.025 |
| 300–399 | 0.0125 |
| 400–499 | 0.00625 |

The learning rate stays constant within each interval and drops at the configured boundaries.

**Advantages**
- Simple to implement and understand.
- Provides explicit control over when the learning rate decreases.
- Useful when training milestones are known.

**Limitations**
- Abrupt reductions can change optimization behavior suddenly.
- Performance depends on selecting suitable decay intervals and factors.

### 2.2 Exponential Decay

Exponential decay reduces the learning rate at every step by multiplying it by a constant factor.

\[
\eta_t=\eta_0\gamma^t
\]

Where \(0<\gamma<1\).

**Example**

Let:

\[
\eta_0=0.1,\quad \gamma=0.9
\]

| Step | Learning rate |
|---|---:|
| 0 | 0.1 |
| 1 | 0.09 |
| 2 | 0.081 |
| 3 | 0.0729 |

Each step retains 90% of the previous learning rate, meaning a 10% decrease relative to its current value.

**Advantages**
- Smooth, continuous decrease.
- Requires only a small number of hyperparameters.
- Can gradually transition from larger updates to smaller ones.

**Limitations**
- A decay factor that is too small can reduce the learning rate too early.
- A factor too close to 1 may produce insufficient decay over the training period.

The decay factor must be selected relative to the intended training duration.

### 2.3 Cosine Decay

Cosine decay reduces the learning rate following a cosine curve. It begins at the initial rate and smoothly approaches a specified minimum.

\[
\eta_t =
\eta_{\min}
+
\frac{\eta_0-\eta_{\min}}{2}
\left(1+\cos\left(\frac{\pi t}{T}\right)\right)
\]

Where:

- \(\eta_0\): initial learning rate.
- \(\eta_{\min}\): minimum learning rate.
- \(T\): total duration of the decay.
- \(t\): current step, between \(0\) and \(T\).

**Example**

Let:

\[
\eta_0=0.1,\quad
\eta_{\min}=0.001,\quad
T=100
\]

At the beginning:

\[
\eta_0=0.1
\]

At the midpoint, \(t=50\):

\[
\eta_{50}
=
0.001+\frac{0.099}{2}(1+\cos(\pi/2))
=0.0505
\]

At the endpoint, \(t=100\):

\[
\eta_{100}=0.001
\]

The learning rate decreases smoothly, without the sudden drops associated with step decay.

**Advantages**
- Smooth transition from larger to smaller updates.
- Gives explicit control over the minimum learning rate.
- Useful when the training horizon is known.

**Limitations**
- Requires choosing a total decay duration and minimum rate.
- Decay that is too aggressive can slow learning before the model has sufficiently converged.

In our implementation, the learning rate stays at the minimum after the configured duration.

### 2.4 Linear Warmup

Warmup gradually increases the learning rate from a small starting value to a target peak over a specified number of steps.

\[
\eta_t
=
\eta_{\text{start}}
+
\frac{t}{W}
\left(\eta_{\text{peak}}-\eta_{\text{start}}\right)
\]

Where:

- \(\eta_{\text{start}}\): starting learning rate.
- \(\eta_{\text{peak}}\): target learning rate.
- \(W\): number of warmup steps.

**Example**

Let:

\[
\eta_{\text{start}}=0.0001,\quad
\eta_{\text{peak}}=0.001,\quad
W=1000
\]

| Step | Learning rate |
|---|---:|
| 0 | 0.0001 |
| 500 | 0.00055 |
| 1000 | 0.001 |

After warmup, the rate remains at the peak in our standalone `LinearWarmup` implementation.

**Why warmup is useful**

Large learning rates can cause unstable early updates, particularly in some large-model and Transformer training configurations. Starting cautiously and increasing the rate gradually can improve early training stability.

Warmup is not universally necessary; its usefulness depends on the model, optimizer, batch size, and training setup.

### 2.5 Warmup Followed by Cosine Decay

A common combined strategy uses two phases:

1. **Warmup:** increase the learning rate linearly to the peak.
2. **Cosine decay:** decrease it smoothly from the peak toward the minimum.

This combines cautious early optimization with progressively smaller updates later in training.

The warmup and cosine phases have separate durations. In a combined schedule, cosine progress starts at zero when warmup ends.

## 3. Choosing Schedule Hyperparameters

Schedule hyperparameters are not universal constants.

- **Initial LR:** choose a rate appropriate for the optimizer and model. A learning-rate range test can help identify a useful range.
- **Decay factor:** controls how quickly step or exponential decay reduces the rate.
- **Step size:** determines when step decay occurs.
- **Minimum LR:** determines how far cosine decay reduces the rate.
- **Total decay duration:** determines when cosine decay reaches its minimum.
- **Warmup duration:** determines how quickly the learning rate reaches its peak.

Training loss alone is not enough to determine the best schedule. Validation performance, stability, training duration, and the behavior of the intended task should also guide selection.

## 4. MyDL Implementation

We implemented four schedule classes in `optimizers/lr_schedules.py`.

### 4.1 StepDecay

```python
class StepDecay:
    def __init__(self, initial_lr=0.1, gamma=0.5, step_size=100):
        if initial_lr <= 0:
            raise ValueError("initial_lr must be positive.")
        if not 0 < gamma < 1:
            raise ValueError("gamma must be between 0 and 1.")
        if not isinstance(step_size, int) or isinstance(step_size, bool) or step_size <= 0:
            raise ValueError("step_size must be a positive integer.")

        self.initial_lr = initial_lr
        self.gamma = gamma
        self.step_size = step_size

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        return self.initial_lr * self.gamma ** (step // self.step_size)
```

### 4.2 ExponentialDecay

```python
class ExponentialDecay:
    def __init__(self, initial_lr=0.1, gamma=0.99):
        if initial_lr <= 0:
            raise ValueError("initial_lr must be positive.")
        if not 0 < gamma < 1:
            raise ValueError("gamma must be between 0 and 1.")

        self.initial_lr = initial_lr
        self.gamma = gamma

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        return self.initial_lr * self.gamma ** step
```

### 4.3 CosineDecay

```python
import math


class CosineDecay:
    def __init__(self, initial_lr=0.1, min_lr=0.001, total_steps=1000):
        if initial_lr <= 0:
            raise ValueError("initial_lr must be positive.")
        if min_lr < 0 or min_lr > initial_lr:
            raise ValueError("min_lr must be between 0 and initial_lr.")
        if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
            raise ValueError("total_steps must be a positive integer.")

        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.total_steps = total_steps

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        progress = min(step, self.total_steps) / self.total_steps
        cosine = (1 + math.cos(math.pi * progress)) / 2

        return self.min_lr + (self.initial_lr - self.min_lr) * cosine
```

### 4.4 LinearWarmup

```python
class LinearWarmup:
    def __init__(self, start_lr=0.0001, peak_lr=0.001, warmup_steps=1000):
        if start_lr < 0:
            raise ValueError("start_lr must be non-negative.")
        if peak_lr <= 0 or peak_lr < start_lr:
            raise ValueError("peak_lr must be positive and >= start_lr.")
        if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps <= 0:
            raise ValueError("warmup_steps must be a positive integer.")

        self.start_lr = start_lr
        self.peak_lr = peak_lr
        self.warmup_steps = warmup_steps

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        progress = min(step / self.warmup_steps, 1.0)

        return self.start_lr + progress * (self.peak_lr - self.start_lr)
```

### 4.5 Integrating a schedule with AdamW

The schedule is independent of the optimizer. During training, the loop calculates the rate for the current step and updates the optimizer's learning-rate attribute.

```python
for step in range(epochs):
    lr = schedule(step)
    optimizer.learning_rate = lr

    predictions = model.forward(X)
    loss = loss_fn.forward(predictions, y)

    grad = loss_fn.backward()
    model.backward(grad)
    optimizer.step(model)
```

This is the integration pattern used in our schedule experiment. The schedule determines the rate; AdamW still calculates its moment estimates and applies its parameter updates.

## 5. Testing

Created `tests/test_lr_schedules.py`.

The tests verify:

- Step-decay interval boundaries.
- Exponential-decay values.
- Cosine initial, midpoint, endpoint, and post-endpoint values.
- Warmup initial, halfway, endpoint, and post-warmup values.
- Invalid hyperparameter configurations.
- Rejection of negative steps.

**Result:** All tests passed.

Run the tests with:

```powershell
python -m pytest tests/test_lr_schedules.py -v
```

## 6. Experiment — Comparing Learning-Rate Schedules

### Objective

Compare constant learning rate, step decay, exponential decay, cosine decay, and warmup followed by cosine decay using the same MyDL XOR model and AdamW optimizer.

**Experiment configuration**

- Dataset: XOR, four examples.
- Model: `Dense(2, 4) → ReLU → Dense(4, 1) → Sigmoid`.
- Optimizer: AdamW.
- Initial model parameters: identical across runs.
- Epochs: 3,000.
- AdamW learning rate for the constant baseline: 0.01.
- AdamW moment parameters: \(\beta_1=0.9\), \(\beta_2=0.99\).
- Weight decay: 0.01.

The schedule configurations were:

| Schedule | Configuration |
|---|---|
| Constant | LR = 0.01 |
| Step decay | Initial LR = 0.01, factor = 0.5, interval = 750 |
| Exponential | Initial LR = 0.01, factor = 0.997 |
| Cosine decay | Initial LR = 0.01, minimum = 0.0001, duration = 3,000 |
| Warmup + cosine | Warmup from 0.001 to 0.01 over 300 steps, then cosine decay to 0.0001 |

### Results

| Epoch | Constant | Step decay | Exponential | Cosine decay | Warmup + cosine |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.832189 | 0.832189 | 0.832189 | 0.832189 | 0.832189 |
| 100 | 0.663926 | 0.663926 | 0.672198 | 0.664002 | 0.696246 |
| 300 | 0.201002 | 0.201002 | 0.466168 | 0.204253 | 0.555749 |
| 500 | 0.038730 | 0.038730 | 0.381985 | 0.041448 | 0.100000 |
| 1,000 | 0.002566 | 0.004123 | 0.356210 | 0.003337 | 0.005153 |
| 2,000 | 0.000028 | 0.000249 | 0.352442 | 0.000134 | 0.000165 |
| 3,000 | 0.00000038 | 0.00006226 | 0.35228006 | 0.00005675 | 0.00006178 |

### Final predictions

The constant, step-decay, cosine-decay, and warmup-plus-cosine configurations learned the XOR pattern. Their predictions approached 0 for negative examples and 1 for positive examples.

The exponential-decay run did not learn the pattern completely. Its final predictions included approximately 0.504 for `[0, 0]` and `[0, 1]`, while the final loss remained approximately 0.35228.

### Analysis

**1. Constant LR performed best in this experiment.**

AdamW with a constant learning rate of 0.01 achieved the lowest final training loss, approximately \(3.8\times10^{-7}\). This small model learned XOR without needing a decay schedule.

**2. Step decay, cosine decay, and warmup-plus-cosine also worked.**

All three achieved low final training loss. Their final losses were higher than the constant-rate baseline because their learning rates became smaller during training.

**3. Exponential decay was too aggressive for this configuration.**

With \(\gamma=0.997\), the learning rate fell to approximately \(1.22\times10^{-6}\) by step 2,999. This severely reduced the size of subsequent updates, and the model's training loss plateaued.

This does not mean exponential decay is inherently bad. A different decay factor or training duration could produce a different result.

**4. Warmup slowed the early progress in this experiment.**

The warmup schedule began at 0.001 rather than 0.01. This caused slower early progress on this small XOR task. Warmup can still be useful in larger or less stable training configurations.

### Limitations

- XOR is a tiny synthetic dataset.
- Final training loss does not establish generalization performance.
- This comparison uses one set of hyperparameters for each schedule.
- The schedules intentionally produce different learning-rate trajectories.

Therefore, the experiment illustrates how schedules affect optimization, not which schedule is universally best.

## 7. Key Takeaways

1. A learning-rate schedule changes the base learning rate during training.
2. Step decay reduces the rate at predefined intervals.
3. Exponential decay reduces the rate proportionally at every step.
4. Cosine decay smoothly approaches a configured minimum.
5. Linear warmup gradually increases the rate during early training.
6. Warmup can be combined with cosine decay.
7. Schedules work alongside adaptive optimizers such as AdamW.
8. The best schedule depends on the model, optimizer, task, and hyperparameters.
9. A constant learning rate can outperform more complex schedules when configured well.


---

# Lesson 12 — Early Stopping and Checkpointing

## 1. Why Do We Need Them?

Training a neural network for more epochs does not always produce a better model.

Two important problems arise during training:

1. Training may continue after validation performance stops improving.
2. The model at the final epoch may be worse than a model saved at an earlier epoch.

**Early stopping** addresses when training should stop. **Checkpointing** addresses which model state should be preserved and restored.

## 2. Training Loss vs. Validation Loss

- **Training loss:** measures error on examples used to update the model's parameters.
- **Validation loss:** measures error on separate examples used to evaluate the model during training.

A typical overfitting pattern is:

- Training loss continues to decrease.
- Validation loss reaches a minimum.
- Validation loss then increases while training loss continues to decrease.

This suggests the model may be fitting the training data increasingly well without improving its performance on unseen data.

Early stopping uses validation performance to decide when further training is no longer providing sufficient improvement.

## 3. Early Stopping

### 3.1 Definition

Early stopping terminates training when validation performance has failed to improve sufficiently for a configured number of consecutive epochs.

Instead of always completing a fixed number of epochs, the training loop monitors validation loss and stops when its stopping condition is satisfied.

### 3.2 Patience

**Patience** specifies the maximum number of consecutive epochs without a qualifying improvement before stopping.

For example, with `patience=3`:

| Epoch | Validation loss | Counter |
|---:|---:|---:|
| 0 | 0.50 | 0 — new best |
| 1 | 0.60 | 1 |
| 2 | 0.55 | 2 |
| 3 | 0.58 | 3 — stop |

The best validation loss remains 0.50. Training stops after three consecutive non-improving epochs.

If a new qualifying best occurs before patience is exhausted, the counter resets to zero.

### 3.3 Minimum Improvement (`min_delta`)

`min_delta` specifies the minimum decrease in validation loss required to count as a meaningful improvement.

If the best loss is \(L_{\text{best}}\), a new validation loss \(L_{\text{new}}\) qualifies when:

\[
L_{\text{new}} < L_{\text{best}}-\text{min\_delta}
\]

For example, if:

\[
L_{\text{best}}=0.50,\qquad
\text{min\_delta}=0.01
\]

A new loss of 0.495 does not qualify, while 0.48 does.

This prevents very small changes from repeatedly resetting patience.

### 3.4 Early Stopping Algorithm

1. Evaluate validation loss after each training epoch.
2. Compare it against the best qualifying loss.
3. If it improves by more than `min_delta`, update the best loss and epoch and reset the counter.
4. Otherwise, increment the counter.
5. Stop when the counter reaches `patience`.

Early stopping does not directly modify gradients or prevent overfitting mathematically. It limits training based on observed validation performance.

## 4. Model Checkpointing

### 4.1 Definition

A **checkpoint** is a saved snapshot of a model or training state at a particular point in training.

For a neural network, the checkpoint may contain:

- Trainable parameters, such as weights and biases.
- Epoch or training step.
- Best validation loss.
- Optimizer state, if exact training resumption is required.
- Other training state needed to resume consistently.

### 4.2 Best-Model Checkpointing

A best-model checkpoint is saved whenever validation performance reaches a new qualifying best.

The workflow is:

1. Train for one epoch.
2. Calculate validation loss.
3. Check whether validation loss has improved.
4. If it has, save the model parameters and associated metadata.
5. Continue training until early stopping triggers.
6. Restore the best saved model.

The final epoch is not necessarily the best epoch. Restoring the best checkpoint prevents the final model from being worse simply because training continued after the best observed validation result.

### 4.3 Early Stopping vs. Checkpointing

| Early stopping | Checkpointing |
|---|---|
| Determines when training should stop | Preserves a model or training state |
| Uses a stopping condition such as patience | Saves a state when a chosen condition is met |
| Reduces unnecessary training | Enables restoration or recovery |
| Does not automatically restore the best model | Does not automatically decide when to stop |

They are complementary, not interchangeable.

### 4.4 Best-Model vs. Latest-Training Checkpoints

- **Best-model checkpoint:** saves the state with the best observed validation performance. Useful for model selection and inference.
- **Latest-training checkpoint:** saves the most recent training state. Useful for recovery after interruption and resuming training.

A production training system may maintain both.

### 4.5 Inference vs. Exact Training Resumption

Restoring the model's weights and biases is enough to perform a forward pass and make predictions.

However, exact training resumption requires additional state. For AdamW, this includes:

- First-moment estimates \(m_t\).
- Second-moment estimates \(v_t\).
- Optimizer timestep.
- Any other state required by the training configuration.

Without the optimizer state, subsequent parameter updates generally differ from those in the original training run.

## 5. MyDL Implementation

### 5.1 EarlyStopping

Implemented in `training/early_stopping.py`.

The class tracks:

- `best_loss`
- `best_epoch`
- `wait`
- `patience`
- `min_delta`
- `is_best`
- `should_stop`

Its `step(validation_loss, epoch)` method evaluates the new validation result and updates the tracking state.

Conceptually:

```python
should_stop = early_stopping.step(
    validation_loss, epoch
)

if early_stopping.is_best:
    checkpoint.save(
        model,
        epoch=epoch,
        validation_loss=validation_loss,
    )

if should_stop:
    break
```

### 5.2 ModelCheckpoint

Implemented in `training/checkpoint.py`.

The checkpoint uses NumPy's `.npz` format to save:

- Dense-layer weights and biases.
- Layer indices.
- Epoch.
- Validation loss.

The implementation copies the parameter arrays when saving, validates parameter shapes before restoration, and rejects incompatible parameterized-layer structures.

It does not use Python pickle.

### 5.3 Tests

Created:

- `tests/test_early_stopping.py`
- `tests/test_checkpoint.py`

The early-stopping tests cover:

- First best epoch.
- Patience counter reset.
- Stopping when patience is exhausted.
- `min_delta` behavior.
- Invalid configuration.
- Non-finite validation loss.

The checkpoint tests cover:

- Saving and restoring weights and biases.
- Preserving predictions after restoration.
- Missing checkpoint files.
- Incompatible model architecture.
- Invalid checkpoint metadata.

**Result:** Both test suites passed.

## 6. Experiment — Early Stopping and Checkpointing

### 6.1 Objective

Demonstrate that early stopping can terminate training based on validation performance and that checkpoint restoration recovers the best observed model parameters.

### 6.2 Configuration

- Dataset: XOR training examples.
- Validation data: four interior points, one in each XOR quadrant.
- Model: `Dense(2, 4) → ReLU → Dense(4, 1) → Sigmoid`.
- Optimizer: AdamW.
- Learning rate: 0.01.
- Maximum epochs: 5,000.
- Patience: 200.
- `min_delta`: \(10^{-6}\).

The validation points are distinct from the four training inputs, though they represent the same underlying XOR task.

### 6.3 Results

| Metric | Result |
|---|---:|
| Best epoch | 4728 |
| Stopping epoch | 4928 |
| Best validation loss | 0.00000542 |
| Restored validation loss | 0.00000542 |

Training stopped at epoch 4928 after 200 consecutive epochs without a qualifying improvement.

The best checkpoint was from epoch 4728, so the model restored the earlier parameters rather than retaining the final training state.

### 6.4 Validation Predictions

| Input | Target | Restored prediction |
|---|---:|---:|
| `[0.1, 0.1]` | 0 | 0.000019 |
| `[0.1, 0.9]` | 1 | 1.000000 |
| `[0.9, 0.1]` | 1 | 1.000000 |
| `[0.9, 0.9]` | 0 | 0.000003 |

All four validation predictions matched the expected XOR labels at the displayed precision.

### 6.5 Analysis

**Early stopping behaved as expected.** It allowed training to continue while qualifying improvements occurred, then stopped when patience was exhausted.

**Checkpoint restoration worked.** The restored validation loss matched the recorded best validation loss, confirming that the saved parameters were restored successfully.

**The best epoch and stopping epoch differed.** Early stopping decides when to end training, while checkpointing preserves the best model observed along the way.

**The experiment has limitations.** XOR is a small synthetic task, and four validation points do not establish generalization across all possible inputs. The experiment demonstrates the implementation and its behavior, not a general claim about model quality.

## 7. Key Takeaways

1. Training loss and validation loss measure different things.
2. Decreasing training loss does not guarantee improving validation performance.
3. Early stopping monitors validation performance and uses patience to decide when to stop.
4. `min_delta` defines what counts as a meaningful improvement.
5. Checkpointing preserves a model state for later restoration.
6. The best model may come from an earlier epoch rather than the final epoch.
7. Restoring weights and biases is sufficient for inference.
8. Exact training resumption requires optimizer and other relevant training state.
9. Early stopping and checkpointing solve related but distinct problems.



# Lesson 13 — Optimization Landscapes & Generalization

## 1. Learning Objectives

Understand how the geometry of a loss function affects optimization, why minimizing training loss does not guarantee generalization, and how to compare optimizers using controlled experiments.

Topics covered:
- Loss landscapes and their geometric features
- Local minima, global minima, saddle points, plateaus, and steep ravines
- Learning-rate effects on optimization
- Flat versus sharp minima
- Optimization versus generalization
- Fair optimizer comparisons
- Experimental evaluation using MyDL

---

## 2. Loss Landscapes

A loss landscape describes how the loss function changes as model parameters change.

For parameters \(\theta\), the optimization objective is:

\[
\theta^* = \arg\min_\theta L(\theta)
\]

Gradient descent updates parameters using:

\[
\theta_{t+1}
=
\theta_t-\eta\nabla L(\theta_t)
\]

Where:
- \(\theta_t\): parameters at step \(t\)
- \(\eta\): learning rate
- \(\nabla L(\theta_t)\): gradient of the loss

The gradient points toward the direction of steepest local increase. Gradient descent moves in the opposite direction to reduce the loss.

### Important landscape features

**Local minimum**
- A point with lower loss than nearby points.
- May not be the lowest-loss point in the entire landscape.

**Global minimum**
- A point with the lowest loss across the entire landscape.

**Saddle point**
- A point that curves upward in some directions and downward in others.
- The gradient can be zero even though the point is not a minimum.
- Can slow optimization, particularly in high-dimensional parameter spaces.

**Plateau**
- A region where gradients are very small.
- Parameter updates become small, so progress can be slow.

**Steep ravine**
- A region where the loss changes rapidly in one direction but slowly in another.
- Gradient descent may oscillate across the steep direction while making slow progress along the shallow direction.

### Key insight

The loss landscape influences how effectively an optimizer can navigate toward a low-loss solution.

---

## 3. Effect of Learning Rate

The learning rate determines the scale of parameter updates.

### Learning rate too large
- Updates may overshoot useful regions.
- Loss can oscillate.
- Optimization may diverge.

### Learning rate too small
- Updates become tiny.
- Convergence can be very slow.
- Training may make little progress within the available budget.

### Learning-rate schedules

A schedule changes the learning rate during training.

Examples studied in earlier lessons:
- Step decay
- Exponential decay
- Cosine decay
- Warmup followed by cosine decay

A schedule can help balance faster initial progress with more controlled later updates.

However, reducing the learning rate is not automatically beneficial. The effect depends on the optimizer, model, data, and current stage of training.

---

## 4. Flat and Sharp Minima

A minimum can be described by how quickly the loss changes around it.

### Sharp minimum
- The loss rises rapidly under small parameter perturbations.
- The solution can be sensitive to small changes in parameters.

### Flat minimum
- The loss changes relatively little under small parameter perturbations.
- The solution may be less sensitive to those perturbations.

Flat minima are sometimes associated with better generalization, but this is not a universal rule.

Important qualifications:
- Flatness depends on parameterization and how it is measured.
- Flatness alone does not prove that a model will generalize better.
- Validation and test performance provide more direct evidence about performance on unseen examples.

---

## 5. Optimization vs Generalization

These concepts describe different goals.

### Optimization

Optimization concerns minimizing the training objective.

A model can achieve very low training loss by fitting the examples it was given.

### Generalization

Generalization concerns performance on unseen examples drawn from the relevant data distribution.

Low training loss does not guarantee good generalization.

### Overfitting

Overfitting occurs when a model fits the training data well but performs poorly on unseen data.

One possible warning sign is a substantial gap between training and validation performance.

### Example

| Model | Training loss | Validation loss |
|---|---:|---:|
| A | 0.001 | 0.20 |
| B | 0.01 | 0.03 |

Model A achieves lower training loss, but Model B has substantially lower validation loss.

Based on this evidence, Model B is preferable for now.

### Dataset roles

**Training set**
- Used to calculate training loss and update model parameters.

**Validation set**
- Used for model selection, hyperparameter tuning, and decisions such as early stopping.

**Test set**
- Reserved for final evaluation after model-selection decisions are complete.

Repeatedly using test performance to choose hyperparameters compromises its role as an independent evaluation.

---

## 6. Fair Optimizer Comparisons

An optimizer comparison should evaluate more than final training loss.

### Control the experimental conditions

Keep consistent:
- Model architecture
- Training and validation data
- Initial parameters where appropriate
- Training budget
- Evaluation metrics
- Data preprocessing

### Tune optimizers appropriately

Different optimizers have different update dynamics. The same learning rate may not be suitable for all of them.

Tune relevant hyperparameters independently, using validation performance to select configurations.

Examples:
- SGD: learning rate
- Momentum: learning rate and momentum coefficient
- Adam: learning rate, beta1, beta2, and epsilon
- AdamW: Adam-style hyperparameters and weight decay

### Evaluate multiple dimensions

1. Convergence speed
2. Final training loss
3. Validation loss
4. Test loss and accuracy
5. Final predictions
6. Stability across random seeds
7. Computational cost and wall-clock time

Epochs, parameter updates, and wall-clock time are different measurements. Fewer epochs do not necessarily mean proportionally less computation.

---

## 7. MyDL Experiment — Optimizer Performance and Generalization

### Objective

Compare SGD, Momentum, Adam, and AdamW on a synthetic XOR classification task while evaluating training, validation, and test performance.

### Dataset

The experiment generated three independent datasets from the same synthetic XOR distribution:

- Training: 512 examples
- Validation: 1,024 examples
- Test: 2,048 examples

The XOR label is determined by whether the two input coordinates fall on opposite sides of 0.5.

The model architecture was:

`Dense(2, 8) → ReLU → Dense(8, 1) → Sigmoid`

The same initial parameters were used across optimizer comparisons for each random seed.

### Experimental setup

- Maximum training budget: 2,000 epochs
- Random seeds: 42, 123, 2026
- Full-batch training
- Learning rates tuned independently for each optimizer
- Validation loss used to select the learning rate
- Target training loss for convergence analysis: 0.05

Selected learning rates:

| Optimizer | Selected learning rate |
|---|---:|
| SGD | 0.3 |
| Momentum | 0.3 |
| Adam | 0.03 |
| AdamW | 0.03 |

These were the best candidates among the tested learning rates, not guaranteed global optima.

### Final results

| Optimizer | Training loss | Validation loss | Test loss | Test accuracy |
|---|---:|---:|---:|---:|
| SGD | 0.131532 | 0.133944 | 0.133530 | 95.87% |
| Momentum | 0.028447 | 0.039548 | 0.040026 | 98.57% |
| Adam | 0.017568 | 0.030429 | 0.027171 | 99.04% |
| AdamW | 0.024432 | 0.035197 | 0.034555 | 98.68% |

### Convergence results

Target: training loss ≤ 0.05.

| Optimizer | Average epochs to target | Runs reaching target |
|---|---:|---:|
| SGD | Not reached within 2,000 epochs | 0/3 |
| Momentum | 778.3 | 3/3 |
| Adam | 609.3 | 3/3 |
| AdamW | 718.3 | 3/3 |

Adam reached the selected training-loss threshold in fewer epochs than the other optimizers in this experiment.

These are epoch counts, not wall-clock performance measurements.

### Observations

**SGD**
- Had the highest final training and validation losses among the four optimizers.
- Did not reach the selected training-loss threshold within the budget.
- Its performance improved considerably as its learning rate increased across the tested range.

**Momentum**
- Reached the target loss in all three runs.
- Achieved substantially better test performance than SGD.

**Adam**
- Had the lowest mean validation and test losses.
- Achieved the highest test accuracy in this comparison.
- Reached the target training loss in the fewest epochs on average.

**AdamW**
- Also reached the target loss in all three runs.
- Did not outperform Adam with the tested settings and weight-decay value.
- This does not mean AdamW is generally inferior to Adam.

### Limitations

- XOR is a synthetic task, so the experiment does not establish which optimizer is best for real-world deep learning.
- Only a limited range of learning rates was tested.
- AdamW was tested with one weight-decay value.
- Three random seeds provide useful exploratory evidence, but are insufficient for strong statistical conclusions.
- The experiment evaluates performance on unseen examples from the same generated distribution, not on a different distribution.
- Test performance should not be repeatedly used to tune hyperparameters.

---

## 8. Key Lessons

1. The loss landscape affects the difficulty of optimization.
2. Learning rates that are too large or too small can hinder training.
3. Flat minima may be associated with robustness, but do not guarantee generalization.
4. Low training loss does not necessarily imply good unseen-data performance.
5. Validation data supports model and hyperparameter selection; test data supports final evaluation.
6. Optimizers should be compared under controlled conditions with reasonable hyperparameter tuning.
7. Convergence speed, final loss, predictive performance, and computational cost are distinct criteria.
8. An optimizer that performs best in one experiment is not automatically best for every model or dataset.

### Final takeaway

**Optimization determines how effectively a model minimizes its training objective; generalization determines how well the learned model performs on unseen data. Both matter when evaluating a trained model.**


## Lesson 14 — Final Experiments & Optimizer Comparison

### 1. Objective

Compare seven optimization algorithms under a common experimental setup:

- Stochastic Gradient Descent (SGD)
- Momentum
- Nesterov Accelerated Gradient (NAG)
- AdaGrad
- RMSProp
- Adam
- AdamW

The goal is to understand their convergence behavior, final performance, generalization, and practical trade-offs.

### 2. Experimental Setup

**Dataset:** Synthetic XOR classification dataset with continuous inputs.

**Model architecture:**
`Dense(2, 8) → ReLU → Dense(8, 1) → Sigmoid`

**Data splits:**
- Training: 512 samples, seed 100
- Validation: 1,024 samples, seed 200
- Testing: 2,048 samples, seed 300

**Random seeds:** 42, 123, 2026

**Maximum training epochs:** 2,000

**Convergence target:** Training loss ≤ 0.05

Each optimizer was evaluated using candidate learning rates. The learning rate with the lowest mean validation loss across three seeds was selected.

AdamW used a weight decay of 0.01. Other optimizer hyperparameters were kept fixed.

### 3. Final Results

Results below are averages across three seeds.

| Optimizer | Best LR | Train Loss | Val Loss | Test Loss | Test Accuracy |
|---|---:|---:|---:|---:|---:|
| SGD | 0.3 | 0.13153 | 0.13394 | 0.13353 | 95.87% |
| Momentum | 0.3 | 0.02845 | 0.03955 | 0.04003 | 98.57% |
| NAG | 0.3 | 0.02888 | 0.03975 | 0.03979 | 98.50% |
| AdaGrad | 0.3 | 0.05008 | 0.05762 | 0.05938 | 98.01% |
| RMSProp | 0.01 | 0.04984 | 0.05610 | 0.05665 | 98.36% |
| Adam | 0.03 | 0.01757 | 0.03043 | 0.02717 | 99.04% |
| AdamW | 0.03 | 0.02443 | 0.03520 | 0.03456 | 98.68% |

### 4. Convergence Comparison

Convergence means reaching the target training loss of 0.05 or lower.

| Optimizer | Mean Epochs to Target | Runs Reaching Target |
|---|---:|---:|
| SGD | Not reached | 0/3 |
| Momentum | 778.3 | 3/3 |
| NAG | 805.7 | 3/3 |
| AdaGrad | 1,283.5 | 2/3 |
| RMSProp | 1,416.0 | 2/3 |
| Adam | 609.3 | 3/3 |
| AdamW | 718.3 | 3/3 |

**Important:** The mean epoch counts for AdaGrad and RMSProp include only successful runs. Their averages are therefore not directly comparable to optimizers that reached the target in all three runs.

### 5. Observations

**SGD**
- Made progress but did not reach the target loss within 2,000 epochs.
- Achieved the weakest final test performance in this experiment.

**Momentum and NAG**
- Converged much faster than plain SGD.
- Produced similar final results.
- Momentum performed slightly better on test accuracy in this experiment.

**AdaGrad**
- Adapted learning rates using accumulated squared gradients.
- Converged in two of three runs.
- Its accumulated gradient history can make effective learning rates progressively smaller.

**RMSProp**
- Used an exponentially weighted average of squared gradients.
- Adapted to different gradient scales.
- Did not reach the target in every run with the selected configuration.

**Adam**
- Combined momentum-like first-moment estimates with second-moment estimates.
- Reached the target fastest on average among the tested optimizers.
- Achieved the lowest test loss and highest test accuracy in this experiment.

**AdamW**
- Separated weight decay from Adam's gradient-based update.
- Performed well, but did not outperform Adam under the particular configuration tested.

### 6. Training Loss vs. Generalization

Training loss measures how well the model fits its training data.

Validation loss helps select hyperparameters and assess performance on unseen data during development.

Test loss and test accuracy provide a final evaluation after model selection.

A lower training loss does not automatically guarantee better generalization. Training, validation, and test metrics should be considered together.

### 7. Runtime and Computational Cost

The observed runtimes were approximately:

| Optimizer | Runtime |
|---|---:|
| SGD | 0.33 s |
| Momentum | 0.43 s |
| NAG | 0.63 s |
| AdaGrad | 0.44 s |
| RMSProp | 0.45 s |
| Adam | 2.25 s |
| AdamW | 2.13 s |

These measurements came from a small experiment and are too short to establish a reliable speed ranking. System noise and implementation overhead can significantly affect them.

A meaningful benchmark should use a larger workload, repeated measurements, and consistent hardware and execution conditions.

Adaptive optimizers also maintain additional state, which can increase memory requirements compared with plain SGD.

### 8. Choosing an Optimizer: Trade-offs

Optimizer selection depends on the task and its constraints.

Consider:
- Final validation and test performance
- Convergence speed
- Training compute and time
- Memory requirements
- Stability across random seeds
- Model size and dataset characteristics
- Deployment requirements

For example, a small performance improvement might not justify a large increase in training cost. Conversely, a substantial improvement may justify the additional expense.

Inference cost should also be considered separately: an optimizer's training overhead does not necessarily mean that the resulting model will be slower during inference.

### 9. Experimental Limitations

- Only three random seeds were used.
- The learning-rate search covered a limited set of candidates.
- AdamW was evaluated with one weight-decay value.
- Runtime measurements were very short.
- Results apply to this model and dataset, not every neural network or task.

More extensive experiments would be needed to establish robust performance differences.

### 10. Key Takeaways

1. Optimizer performance depends on hyperparameter selection.
2. Momentum can substantially improve upon plain SGD.
3. Adaptive optimizers can converge quickly, but may require more memory and computation.
4. Lower training loss does not guarantee better generalization.
5. Fair evaluation requires separate training, validation, and test sets.
6. Repeated runs help identify whether results are stable.
7. There is no universally best optimizer.
8. The right optimizer is the one whose measured performance justifies its computational and practical costs for the specific task.

**Final principle:** Optimization is not about finding a universally superior algorithm. It is about choosing an effective trade-off for the problem being solved.



# Chapter 7 Progress

- [x] Lesson 1 — Optimization Foundations
- [x] Lesson 2 — Gradient Descent and Its Derivation
- [x] Lesson 3 — Batch, Stochastic, and Mini-Batch Gradient Descent
- [x] Lesson 4 — Gradient Noise and Learning-Rate Stability
- [x] Lesson 5 — Momentum
- [x] Lesson 6 — Nesterov Accelerated Gradient (NAG)
- [x] Lesson 7 — AdaGrad: implementation, tests, and experiment
- [x] Lesson 8 — RMSProp
- [x] Lesson 9- Adam
- [x] Lesson 10- AdamW
- [x] Lesson 11 - Learning Rate Schedules
- [x] Lesson 12 - Early Stopping and Checkpointing
- [x] Lesson 13 - Loss Landscapes and Optimizers
- [x] Lesson 14 - Final Experiments & Optimizer Comparision