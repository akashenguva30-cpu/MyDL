# Chapter 10 — Normalization

## 1. Why Normalization?

Normalization helps control the distribution and scale of activations inside a neural network.

As data passes through multiple layers, activation distributions can vary during training. This can make optimization harder, particularly in deeper networks.

Normalization can help by:
- Stabilizing activation scales.
- Improving optimization behavior.
- Making training less sensitive to initialization and learning-rate choices in some settings.
- Supporting effective training of deeper neural networks.

Normalization is not guaranteed to improve every model or produce a lower final loss.

## 2. Batch Normalization (BatchNorm)

BatchNorm normalizes each feature using statistics calculated across the current mini-batch.

For an input \(X\) with shape \((N,D)\):
- \(N\): batch size.
- \(D\): number of features.

### Forward Pass

For each feature \(j\), calculate the batch mean:

\[
\mu_j=\frac{1}{N}\sum_{i=1}^{N}X_{ij}
\]

Calculate the batch variance:

\[
\sigma_j^2=\frac{1}{N}\sum_{i=1}^{N}(X_{ij}-\mu_j)^2
\]

Normalize the feature:

\[
\hat X_{ij}=
\frac{X_{ij}-\mu_j}{\sqrt{\sigma_j^2+\epsilon}}
\]

Apply learnable scale and shift parameters:

\[
Y_{ij}=\gamma_j\hat X_{ij}+\beta_j
\]

Here:
- \(\epsilon\): small constant for numerical stability.
- \(\gamma\): learnable scale parameter, initialized to 1.
- \(\beta\): learnable shift parameter, initialized to 0.

### Training vs. Inference

**During training:**
- Uses the current batch mean and variance.
- Updates running mean and variance using momentum.

**During inference:**
- Uses the stored running mean and variance.
- Does not calculate normalization statistics from the current inference batch.

Running statistics are updated as:

\[
\mu_{\text{run}}\leftarrow
m\mu_{\text{run}}+(1-m)\mu_{\text{batch}}
\]

The running variance is updated in the same manner.

### Backpropagation

BatchNorm must propagate gradients through the normalization operation and calculate gradients for its learnable parameters.

The parameter gradients are:

\[
\frac{\partial L}{\partial \gamma}
=\sum_i \frac{\partial L}{\partial Y_i}\hat X_i
\]

\[
\frac{\partial L}{\partial \beta}
=\sum_i \frac{\partial L}{\partial Y_i}
\]

The input gradient accounts for the dependence of the batch mean and variance on every sample in the batch.

## 3. Layer Normalization (LayerNorm)

LayerNorm normalizes features **within each individual sample**, rather than across the batch.

For an input of shape \((N,D)\), calculate the mean and variance across the \(D\) features of each row.

### Forward Pass

For sample \(i\):

\[
\mu_i=\frac{1}{D}\sum_{j=1}^{D}X_{ij}
\]

\[
\sigma_i^2=\frac{1}{D}\sum_{j=1}^{D}(X_{ij}-\mu_i)^2
\]

Normalize:

\[
\hat X_{ij}=
\frac{X_{ij}-\mu_i}{\sqrt{\sigma_i^2+\epsilon}}
\]

Apply learnable scale and shift:

\[
Y_{ij}=\gamma_j\hat X_{ij}+\beta_j
\]

### Key Characteristics

- Statistics are calculated independently for each sample.
- Does not require running mean or running variance.
- Behaves consistently during training and inference.
- Commonly used in Transformer architectures.

## 4. BatchNorm vs. LayerNorm

| Property | BatchNorm | LayerNorm |
|---|---|---|
| Normalization axis | Across batch samples, per feature | Across features, per sample |
| Statistics depend on batch composition | Yes, during training | No |
| Running statistics | Yes | No |
| Training/inference behavior | Different statistics are used | Same normalization procedure |
| Common applications | CNNs and fully connected networks | Transformers and sequence models |

## 5. Root Mean Square Normalization (RMSNorm)

RMSNorm normalizes using the root mean square (RMS) of the features, without subtracting their mean.

For each sample:

\[
\operatorname{RMS}(X_i)=
\sqrt{\frac{1}{D}\sum_{j=1}^{D}X_{ij}^2+\epsilon}
\]

Normalize and scale:

\[
Y_{ij}=\gamma_j\frac{X_{ij}}{\operatorname{RMS}(X_i)}
\]

Key points:
- Does not subtract the mean.
- Does not use a learnable shift parameter \(\beta\) in our implementation.
- Uses fewer operations than LayerNorm.
- Commonly used in modern large language model architectures.

## 6. Group Normalization (GroupNorm)

GroupNorm divides the features of each sample into groups and normalizes within each group.

If the feature dimension is \(D\) and there are \(G\) groups, each group contains \(D/G\) features, assuming \(D\) is divisible by \(G\).

For a group containing \(K\) features:

\[
\mu_g=\frac{1}{K}\sum_{j\in g}X_j
\]

\[
\sigma_g^2=\frac{1}{K}\sum_{j\in g}(X_j-\mu_g)^2
\]

Each feature is normalized using its group's statistics, followed by learnable scale and shift parameters.

Key points:
- Does not depend on other samples in the batch.
- Can work well with small batch sizes.
- Commonly used in computer vision.
- Our implementation operates on two-dimensional inputs.

## 7. Integrating Normalization into MyDL

Implemented normalization layers:
- `layers/batchnorm.py`
- `layers/layernorm.py`
- `layers/rmsnorm.py`
- `layers/groupnorm.py`

Each layer implements `forward()` and `backward()` and stores the gradients needed for parameter updates.

### Trainable Parameters

BatchNorm, LayerNorm and GroupNorm have:
- `gamma`
- `beta`
- `dgamma`
- `dbeta`

RMSNorm has:
- `gamma`
- `dgamma`

RMSNorm does not have a `beta` parameter in our implementation.

The optimizer parameter-discovery helper was updated to support normalization layers and layers that do not have a bias or shift parameter:

`optimizers/_parameters.py`

The optimizer implementations use this helper to discover initialized trainable parameters and their gradients. This lets the optimizers update normalization parameters alongside Dense-layer parameters.

The normalization optimizer tests cover seven optimizers:
- SGD
- Momentum
- Adam
- AdaGrad
- RMSProp
- AdamW
- Nesterov

All four normalization layers were tested with these optimizers.

## 8. Experiment: Comparing Normalization Methods

Experiment file:

`experiments/compare_normalization.py`

The experiment compares:
1. A network without normalization.
2. A network with BatchNorm.
3. A network with LayerNorm.

### Experimental Setup

- Dataset: 512 synthetic samples.
- Input features: 8.
- Hidden units: 32.
- Task: Binary classification.
- Hidden activation: ReLU.
- Output activation: Sigmoid.
- Loss function: Binary cross-entropy.
- Optimizer: SGD.
- Learning rate: 0.03.
- Epochs: 500.
- Random seed: 42.

The Dense layers begin with matching weights across the three configurations to make the comparison more controlled.

### Results

| Configuration | Initial loss | Final training-mode loss | Final inference-mode loss |
|---|---:|---:|---:|
| No normalization | 0.854319 | 0.472048 | 0.471945 |
| BatchNorm | 0.771954 | 0.482979 | 0.482892 |
| LayerNorm | 0.778108 | 0.483258 | 0.483174 |

### Observations

1. All three models learned, reducing their loss over training.
2. The model without normalization achieved the lowest final loss in this experiment.
3. BatchNorm and LayerNorm achieved very similar final losses.
4. BatchNorm's inference-mode loss was close to its training-mode loss, indicating that its running statistics tracked the training activations reasonably well.
5. Normalization does not guarantee a lower final loss. Its effect depends on the model, data, optimizer, hyperparameters and training setup.

These results apply to this specific experiment and should not be generalized to all neural networks.

## 9. Testing

The normalization optimizer test suite contains 28 combinations:

- 7 optimizers.
- 4 normalization layers.

Command:

```powershell
python -m pytest tests/test_normalization_optimizers.py -v
```

Result: **28 tests passed.**

The full test suite was also run, and the user confirmed it passed after fixing Momentum's invalid-learning-rate validation.

## 10. Key Takeaways

- BatchNorm normalizes each feature using statistics across the batch.
- LayerNorm normalizes features independently within each sample.
- RMSNorm scales by the root mean square without subtracting the mean.
- GroupNorm normalizes features within groups for each sample.
- BatchNorm uses running statistics during inference.
- Normalization layers contain trainable parameters that must be included in backpropagation and optimizer updates.
- Optimizers must support layers with different parameter sets, including RMSNorm's lack of a shift parameter.
- Normalization is a tool for improving training behavior, not a guarantee of better results in every experiment.

**Chapter 10 complete: Normalization.**
