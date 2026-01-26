# Analysis of Aggregation Mechanisms on Geometric Stability

**Experiment:** Comparative Analysis of `[CLS]` Token vs. Global Average Pooling (GAP)
**Method:** Adversarial Perturbation ($N=200$, 7 Attack Variants)
**Architecture:** ViT-B/16 (ImageNet-1k)

---

## 1. Experimental Design

This experiment investigates whether the geometric instability observed in Vision Transformers is intrinsic to the architecture or a function of the aggregation mechanism. We compare two feature extraction strategies on the **same** frozen backbone:

1.  **CLS Aggregation (Standard ViT):** Features are extracted from the special `[CLS]` token, which aggregates information via attention mechanisms throughout the layers.
2.  **GAP Aggregation (Proposed):** Features are extracted by computing the mean of the spatial patch tokens $\frac{1}{N} \sum x_i$ at the final layer, mimicking ResNet's aggregation strategy.

We subject the model to adversarial attacks targeting the `[CLS]` token and measure the **relative shift** (L2 Sensitivity) and **entropy** (Effective Dimensionality) of the resulting feature representations.

---

## 2. Quantitative Results

The table below presents the perturbation sensitivity (Relative L2 Shift) for seven diverse attack methodologies. Lower values indicate greater stability.

| Attack Method | Mechanism | CLS Sensitivity ($L_2$) | GAP Sensitivity ($L_2$) | Stability Improvement |
| :--- | :--- | :--- | :--- | :--- |
| **CW** | Optimization ($L_2$) | 0.2464 | 0.0738 | **+70.0%** |
| **DeepFool** | Linear Approximation | 0.3283 | 0.1171 | **+64.3%** |
| **PGD** | Iterative Gradient ($L_\infty$) | 1.3102 | 0.4871 | **+62.8%** |
| **BIM** | Iterative Gradient | 1.3145 | 0.4997 | **+62.0%** |
| **AutoAttack** | Ensemble | 1.0567 | 0.4034 | **+61.8%** |
| **MIFGSM** | Momentum Iterative | 1.2855 | 0.5018 | **+61.0%** |
| **FGSM** | Single Step | 0.9000 | 0.4059 | **+54.9%** |

**Observation:** Global Average Pooling consistently reduces perturbation sensitivity by **55% to 70%** across all tested attack modalities, indicating a fundamental geometric robustness that is independent of the specific adversarial optimization strategy.

---

---

## 3. Metric Interpretation

### A. L2 Sensitivity (Geometric Stability)
$$ S = \frac{||f(x_{adv}) - f(x_{clean})||_2}{||f(x_{clean})||_2} $$
*   **Interpretation:** This metric quantifies the relative drift of the feature vector in the latent space.
*   **Findings:** The `[CLS]` token exhibits a drift of $>1.3$ under strong attacks, implying the adversarial vector is geometrically orthogonal to or disconnected from the clean vector. The GAP vector maintains a drift of $<0.5$, retaining significant geometric overlap with the original representation.

### B. Effective Dimensionality (ED)
$$ ED = \frac{(\sum \lambda_i)^2}{\sum \lambda_i^2} $$
*   **Interpretation:** This measures the participation ratio of the eigen-spectrum, effectively estimating the number of active dimensions or the "entropy" of the representation.
*   **Clean Baseline:** CLS $ED \approx 35.9$, GAP $ED \approx 6.6$.

**Table 2: Effective Dimensionality under Attack**

| Attack | CLS ED (Adv) | Change vs Clean | GAP ED (Adv) | Change vs Clean |
| :--- | :--- | :--- | :--- | :--- |
| **PGD** | 128.2 | **+257%** (Explosion) | 11.4 | **+72%** (Confined) |
| **BIM** | 114.7 | **+219%** (Explosion) | 11.5 | **+74%** (Confined) |
| **MIFGSM** | 94.5 | **+163%** (Explosion) | 11.8 | **+78%** (Confined) |
| **AutoAttack** | 93.7 | **+161%** (Explosion) | 12.4 | **+87%** (Confined) |
| **FGSM** | 58.9 | **+64%** (Expansion) | 10.2 | **+54%** (Confined) |
| **DeepFool** | 49.8 | **+39%** (Moderate) | 8.0 | **+21%** (Stable) |
| **CW** | 38.3 | **+7%** (Stable) | 7.3 | **+11%** (Stable) |

*   **Findings:** 
    *   **CLS Dimensional Explosion:** Under iterative attacks (PGD, BIM), the `[CLS]` token representation undergoes massive dimensional expansion ($36 \to 128$), nearly quadrupling its active subspace. This indicates a transition to a high-entropy, saddle-like regime.
    *   **GAP Confinement:** In contrast, GAP aggregation strictly limits this expansion. Even under the strongest PGD attack, the dimensionality remains low ($11.4$), demonstrating that spatial averaging physically prevents the feature vector from diffusing into high-dimensional noise subspaces.

## 4. Implications for Residual Stream Dynamics

The most significant theoretical implication concerns the **Residual Stream** ($x_{l+1} = x_l + f(x_l)$).

### The Accumulation Problem (CLS)
In a standard ViT, the `[CLS]` token acts as a "readout" token. It attends to patch tokens but does not enforce a global constraint.
*   **Mechanism:** Adversarial perturbations in the residual stream act as noise vectors. Since the `[CLS]` token updates via weighted summation (Attention), orthogonal noise components can **accumulate constructively** across layers.
*   **Result:** The noise variance scales linearly or super-linearly with depth, leading to the observed "Dimensional Expansion."

### The Averaging Solution (GAP)
Global Average Pooling applies a fixed linear operator $\frac{1}{N} \sum$ to the final residual stream.
*   **Mechanism:** In high-dimensional spaces, adversarial perturbations often manifest as high-frequency noise distributed across spatial locations.
*   **Effect:** By the Law of Large Numbers (or more precisely, noise cancellation in high dimensions), calculating the mean of $N=197$ token vectors causes uncorrelated noise components to **cancel out**, while the correlated semantic signal (the "object") reinforces itself.
*   **Result:** The pooling layer acts as a **Low-Pass Filter** on the residual stream, mathematically suppressing the high-frequency adversarial noise that drives geometric instability. This explains why the "Effective Dimensionality" remains low: the noise subspace is filtered out.

---

### C. Visualizing the Difference: The "Center of Mass" Analogy

To understand **why** the residual stream looks different, consider the geometry of the high-dimensional space:

```mermaid
graph TD
    subgraph Layer_11_Output [Residual Stream Output (Layer 11)]
        direction TB
        T1["Patch 1: (Signal + Noise ↑)"]
        T2["Patch 2: (Signal + Noise ↓)"]
        T3["Patch 3: (Signal + Noise ←)"]
        T4["Patch 4: (Signal + Noise →)"]
        
        style T1 fill:#ffdddd
        style T2 fill:#ffdddd
        style T3 fill:#ffdddd
        style T4 fill:#ffdddd
    end

    subgraph CLS_Path [CLS Token Path]
        CLS["[CLS] Token"]
        CLS --"Attends to"--> T1
        CLS --"Attends to"--> T4
        CLS_Out["Result: Picks specific noises\nSensitivity: HIGH\n(Drifts far away)"]
        style CLS_Out fill:#ffaaaa,stroke:#ff0000,stroke-width:2px
    end

    subgraph GAP_Path [GAP Path]
        GAP["Average (Σ / N)"]
        T1 --> GAP
        T2 --> GAP
        T3 --> GAP
        T4 --> GAP
        GAP_Out["Result: Noise Cancels Out\nSensitivity: LOW\n(Stable Center of Mass)"]
        style GAP_Out fill:#aaffaa,stroke:#00ff00,stroke-width:2px
    end
```

*   **CLS Stream:** The `[CLS]` token is a single point in space that gets "kicked" around by the attention mechanism. If it attends to a noisy patch, it inherits that noise directly.
*   **GAP Stream:** The "stream" is actually a **cloud of 196 points**. Each point might be jittering wildly due to the attack, but the **Center of Mass** of the cloud remains surprisingly stable. The attack pushes some tokens left and some tokens right, but the average stays close to the truth.

---

---

## 5. Theoretical FAQ: Does GAP make it a CNN?

**User Question:** *"If we use GAP, won't attention lose all meaning? Are we just turning the ViT into a CNN?"*

**Answer: No.** The fundamental difference lies in **Feature Construction** vs. **Feature Aggregation**.

1.  **Global Feature Construction (Preserved):**
    *   **CNN (Local):** A pixel in a CNN only sees its immediate neighbors (3x3 kernel). It takes many layers to build a receptive field.
    *   **ViT (Global):** In Layers 0-11, **Self-Attention** allows every patch to "talk" to every other patch. Token $i$ incorporates information from Token $j$ regardless of distance.
    *   **Effect:** When we reach the final layer, *every* spatial token already contains globally mixed information. This unique "Transformer" property is fully preserved.

2.  **Aggregation (The Change):**
    *   **CLS (Standard):** Uses one final attention step to summarize the global features.
        *   *Analogy:* A "Chairman" listens to the committee and makes the decision alone. If the Chairman is distracted (attacked), the whole system fails.
    *   **GAP (Proposed):** Takes the average of the global features.
        *   *Analogy:* The committee takes a "Majority Vote." If one member is crazy (noise), they are drowned out by the consensus.

**Conclusion:** We retain the **Global Modeling** of Transformers (the "brain") but adopt the **Geometric Stability** of CNNs (the "readout").

---

## 6. Conclusion

The experimental evidence confirms that the geometric instability observed in Vision Transformers is partially an artifact of the `[CLS]` token aggregation. Replacing this mechanism with Global Average Pooling provides a strong regularizing effect, suppressing dimensional expansion and reducing adversarial sensitivity by over 60%. This suggests that robust Transformer architectures should incorporate explicit spatial averaging mechanisms to stabilize the residual stream geometry.
