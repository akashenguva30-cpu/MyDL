
# Chapter 9 — Regularization

## Overview

Regularization refers to techniques used to improve a neural network's ability to generalize to unseen data and reduce overfitting.

This chapter covers:

1. Overfitting and generalization
2. L1 and L2 regularization
3. Dropout
4. Early stopping and data augmentation
5. Experiments and regularization strategy

The objective was to understand the mathematical foundations, implement regularization techniques in MyDL, write tests, and evaluate their behavior through experiments.

---

# Lesson 1 — Overfitting and Generalization

## 1.1 Overfitting

Overfitting occurs when a model learns the training examples too specifically, including noise and accidental correlations, and consequently performs poorly on unseen data.

Typical symptoms:

- Very low training loss.
- High training accuracy.
- Worse validation performance.
- A growing gap between training and validation metrics.

Example:

| Metric | Value |
|---|---:|
| Training accuracy | 99% |
| Validation accuracy | 72% |

This indicates a possible generalization problem.

## 1.2 Underfitting

Underfitting occurs when a model is unable to learn the underlying patterns adequately.

Typical symptoms:

- High training loss.
- Low training accuracy.
- Poor validation performance.
- Both training and validation performance may be weak.

## 1.3 Generalization

Generalization is a model's ability to perform well on examples that were not used to train it.

The objective is not simply to minimize training loss. It is to learn patterns that remain useful on unseen examples.

## 1.4 Training and validation loss

A common overfitting pattern is:

- Training loss continues decreasing.
- Validation loss reaches a minimum and then begins increasing.

The model may be fitting the training data increasingly well without improving its performance on unseen data.

## 1.5 Dataset roles

- Training set: used to update model parameters.
- Validation set: used for model selection, hyperparameter tuning, and early stopping.
- Test set: reserved for final evaluation after model selection.

The test set should not be repeatedly used to tune the model.

---

# Lesson 2 — L1 and L2 Regularization

## 2.1 General regularization objective

Regularization adds a penalty to the data loss:

L_total = L_data + λR(W)

Where:

- L_data: loss measuring prediction errors.
- R(W): regularization penalty.
- λ: regularization strength.
- W: trainable weights.

Increasing λ increases the influence of the penalty. Excessive regularization can cause underfitting.

## 2.2 L1 regularization

L1 penalizes the absolute magnitudes of weights.

Formula:

L_total = L_data + λ Σ|w_i|

Gradient:

∂L_total/∂w_i = ∂L_data/∂w_i + λ sign(w_i)

Properties:

- Encourages smaller weights.
- Can encourage sparse weight matrices.
- May drive some weights exactly to zero.
- The absolute-value function is not differentiable at zero; a subgradient is used there.

The implementation uses sign(0) = 0.

## 2.3 L2 regularization

Using the half-squared convention:

L_total = L_data + (λ/2) Σ(w_i²)

Gradient:

∂L_total/∂w_i = ∂L_data/∂w_i + λw_i

Properties:

- Penalizes large weights more strongly as their magnitude grows.
- Encourages weights to shrink.
- Usually does not drive weights exactly to zero.

The factor 1/2 simplifies the derivative by cancelling the factor of 2.

## 2.4 L1 versus L2

| Property | L1 | L2 |
|---|---|---|
| Penalty | Sum of absolute values | Half the sum of squared values |
| Gradient contribution | λ sign(W) | λW |
| Typical effect | Can encourage sparsity | Shrinks large weights |
| Exact zeros | Possible | Not generally expected |

The relative effectiveness of either method depends on the dataset, architecture, and regularization strength.

## 2.5 MyDL implementation

File: `regularization.py`

Implemented functionality:

- Select `l1`, `l2`, or no regularization.
- Validate the regularization method and strength.
- Calculate the penalty across layers containing weights.
- Calculate regularization gradients.
- Return zero penalty and gradients when strength is zero or regularization is disabled.

The L2 penalty uses:

0.5 × λ × Σ(W²)

The L1 penalty uses:

λ × Σ|W|

Biases are not included in these penalties.

## 2.6 SGD integration

File: `optimizers/sgd.py`

Regularization is applied to the weight gradient:

dW_total = dW_data + dW_regularization

Then:

W = W - learning_rate × dW_total

Biases are updated using their data gradients and are not regularized by this implementation.

Regularization support was added to SGD. Other optimizers should not be assumed to support the same interface unless explicitly implemented.

---

# Lesson 3 — Dropout

## 3.1 Definition

Dropout is a regularization technique that randomly sets a subset of neuron activations to zero during training.

The objective is to reduce excessive dependence on particular neuron configurations and improve generalization.

Dropout does not permanently remove neurons or weights.

## 3.2 Forward pass

Let H be the activation matrix.

Generate a random binary mask M, where each element is:

- 1 with probability 1 - p.
- 0 with probability p.

Here, p is the dropout rate.

Without scaling:

H_masked = H ⊙ M

The symbol ⊙ denotes element-wise multiplication.

## 3.3 Inverted Dropout

Inverted Dropout scales surviving activations during training:

H_drop = (H ⊙ M) / (1 - p)

This scaling preserves the expected activation value.

For an activation h_i:

E[h_drop_i] = h_i

This follows because an activation survives with probability 1 - p and is scaled by 1/(1 - p) when it survives.

The scaling compensates for dropped activations. The random masking itself produces the regularization effect.

## 3.4 Example

Given:

H = [3, 5, 2]

Dropout rate:

p = 0.5

One possible mask:

M = [1, 0, 1]

After masking:

H ⊙ M = [3, 0, 2]

After inverted scaling:

H_drop = [6, 0, 4]

The second activation is dropped for this training pass.

## 3.5 Backpropagation

The gradient is multiplied by the same mask and scaling factor:

∂L/∂H = ∂L/∂H_drop ⊙ M/(1 - p)

If an activation is dropped, its gradient through that Dropout operation is zero for that pass.

The same mask must be reused during the backward pass. Generating a new mask in backward would produce an incorrect gradient for the forward computation.

## 3.6 Training versus inference

During training:

- Generate a random mask.
- Zero selected activations.
- Scale surviving activations.
- Apply the same mask during backpropagation.

During inference:

- Disable Dropout.
- Use all activations.
- Do not apply additional scaling because inverted scaling was already performed during training.

## 3.7 MyDL implementation

File: `layers/dropout.py`

Implemented functionality:

- Configurable dropout rate.
- Rate validation in the interval [0, 1).
- Random masks generated using NumPy.
- Inverted Dropout scaling.
- Backward propagation using the saved mask.
- Inference mode that returns activations unchanged.
- Zero-rate behavior that returns activations unchanged.

The layer follows the existing MyDL `forward()` and `backward()` interfaces and uses a `training` flag.

## 3.8 Integration

Dropout was integrated into the `Sequential` workflow.

- `fit()` enables training mode for layers that expose a `training` attribute.
- After successful training, those layers are switched to inference mode.
- `predict()` also disables Dropout before producing predictions.

A limitation of this design is that a direct `forward()` call does not automatically change the mode. The caller must ensure the correct mode is set.

If training raises an exception, the current `fit()` implementation may not execute its final mode reset. A `try/finally` block would make that behavior more robust.

## 3.9 Dropout experiments

### Statistical scaling experiment

File: `experiments/test_dropout_behavior.py`

Input:

[2, 4, 6, 8]

Dropout rate:

p = 0.5

The experiment sampled 10,000 random masks and calculated the mean output.

Observed mean:

[1.9932, 4.0296, 5.9928, 7.9616]

Absolute differences from the original input:

[0.0068, 0.0296, 0.0072, 0.0384]

Interpretation:

The mean outputs were close to the original inputs, as expected from inverted Dropout. The differences arose from finite random sampling.

### XOR comparison

File: `experiments/compare_dropout.py`

Dataset: four examples of XOR.

| Metric | Baseline | Dropout, rate 0.2 |
|---|---:|---:|
| Final BCE loss | 0.002097 | 0.162868 |
| Training accuracy | 100% | 100% |

Both models classified all four XOR examples correctly.

The baseline produced more confident probabilities, resulting in a lower BCE loss. Dropout made optimization harder in this experiment.

This experiment demonstrates implementation behavior, not improved generalization. Four XOR examples are insufficient to establish which model generalizes better on realistic unseen data.

---

# Lesson 4 — Early Stopping and Data Augmentation

## 4.1 Early stopping

Early stopping monitors validation performance and stops training when improvement stalls.

Important concepts:

- Validation loss: performance on held-out validation examples.
- Patience: number of consecutive epochs without sufficient improvement.
- Best checkpoint: saved model parameters associated with the best validation performance.

A robust workflow saves the best checkpoint and restores it after training stops.

Early stopping and checkpointing were already implemented in Chapter 7.

Relevant files:

- `training/early_stopping.py`
- `training/checkpoint.py`

These implementations were reused conceptually rather than rebuilt from scratch.

## 4.2 Data augmentation

Data augmentation creates modified versions of training examples while preserving their correct labels.

The objective is to increase useful variation in the training data and reduce dependence on incidental details.

Examples of image augmentation:

- Horizontal flipping.
- Cropping.
- Small rotations.
- Brightness changes.
- Appropriate noise.

Augmentations must be suitable for the task. A transformation that changes the class introduces incorrect labels.

For example, rotating a handwritten 6 by 180 degrees may make it resemble a 9. Such a transformation may be inappropriate if the label remains 6.

## 4.3 Online and offline augmentation

Offline augmentation:

- Generate transformed examples beforehand.
- Store the transformed examples.

Online augmentation:

- Generate random transformations during training.
- Different training passes may see different variations.

Online augmentation can create variety without storing every possible transformation.

## 4.4 Data splitting and leakage

The dataset should be split before augmentation.

- Augment the training data as appropriate.
- Keep validation data unaugmented for consistent model selection.
- Keep the test set untouched until final evaluation.

If transformed versions of the same original example appear in both training and validation, the measured validation performance may be overly optimistic.

## 4.5 MyDL augmentation demonstration

File: `experiments/data_augmentation_demo.py`

The experiment added small Gaussian noise to a synthetic numerical dataset:

X_augmented = X + noise

The labels remained unchanged under the assumption that these small perturbations did not change the class.

Observed behavior:

- Feature values changed slightly.
- Labels remained the same.
- Dataset shape remained (3, 2).

This was a conceptual demonstration, not a complete image-augmentation pipeline. Noise is only appropriate when the task can tolerate the resulting perturbations.

---

# Lesson 5 — Experiments and Regularization Strategy

## 5.1 Summary of observed results

| Experiment | Observation |
|---|---|
| L1/L2 regularization on XOR | Both techniques reduced weight magnitudes while preserving correct XOR classifications. |
| Dropout on XOR | Both models reached 100% training accuracy, but Dropout had higher final BCE loss. |
| Dropout scaling | Mean outputs over 10,000 random masks were close to original activations. |
| NumPy augmentation | Feature values changed while labels remained unchanged under the chosen assumption. |

## 5.2 L1/L2 experiment interpretation

The XOR experiments showed that regularization could reduce weight magnitudes while preserving the learned classifications.

The baseline achieved lower training data loss, while the regularized models had smaller weight norms.

A smaller weight norm alone does not establish better generalization.

## 5.3 Dropout experiment interpretation

The baseline and Dropout models both classified all four XOR examples correctly.

However, the Dropout model had higher BCE loss and less confident predictions.

This is consistent with Dropout making optimization more challenging in this small experiment.

No conclusion about improved generalization can be drawn from these results alone.

## 5.4 A sound model-selection workflow

1. Establish a baseline.
2. Split the dataset into training, validation, and test sets.
3. Diagnose possible overfitting using training and validation metrics.
4. Introduce an appropriate regularization technique.
5. Keep comparisons fair by controlling the data split, training budget, and model configuration.
6. Tune regularization strengths using validation performance.
7. Consider multiple random seeds when training is stochastic.
8. Select the model based on validation performance.
9. Evaluate the selected model on the test set at the end.

Do not repeatedly tune against the test set.

## 5.5 Choosing a technique

| Technique | Main mechanism |
|---|---|
| L1 | Penalizes absolute weight magnitudes and can encourage sparsity |
| L2 | Penalizes squared weight magnitudes and shrinks weights |
| Dropout | Randomly masks activations during training |
| Early stopping | Stops based on validation performance |
| Data augmentation | Creates realistic, label-preserving training variations |

These methods can be combined, but excessive regularization can cause underfitting. Their effectiveness depends on the data, architecture, and training procedure.

---

# Chapter 9 — Final Takeaways

1. Training performance alone does not establish generalization.
2. L1 and L2 regularization modify the objective and its gradients.
3. Dropout randomly masks activations and uses inverted scaling during training.
4. The Dropout backward pass must reuse the forward mask.
5. Dropout is disabled during inference.
6. Early stopping uses validation performance and should retain the best checkpoint.
7. Data augmentation must preserve the correct labels and avoid data leakage.
8. Validation performance guides model selection; the test set is reserved for final evaluation.
9. Regularization is not guaranteed to improve every model or dataset.
10. Experiments must support the conclusions drawn from them.

---

# Implementation Checklist

- [x] Overfitting and generalization concepts covered.
- [x] L1/L2 penalty and gradient implementation added.
- [x] SGD regularization integration added.
- [x] Dropout forward and backward behavior implemented.
- [x] Dropout inference behavior tested.
- [x] Dropout scaling experiment completed.
- [x] XOR regularization and Dropout comparisons completed.
- [x] Data augmentation demonstration completed.



