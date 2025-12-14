# Project: Nonlinear Daily Load Modeling with Classical Optimization

Owner: \<your name\>  
Team: Data Science (Jupyter / Python stack)  
Dataset: **UCI “Individual household electric power consumption”**

---

## 1. Background and Related Work

### 1.1 Dataset

We use the **“Individual household electric power consumption”** dataset from the UCI Machine Learning Repository. It contains:

- 2,075,259 measurements of one household’s electric power usage
- Time range: December 2006 – November 2010
- Sampling: one-minute intervals
- Key variables: `Global_active_power`, `Global_reactive_power`, `Voltage`, `Global_intensity`, `Sub_metering_1–3`, plus `Date`/`Time` stamps :contentReference[oaicite:0]{index=0}  

This dataset has been used for load forecasting and time-series modeling in prior work, often with more complex methods such as neural networks and advanced forecasting models. :contentReference[oaicite:1]{index=1}  

### 1.2 Existing Modeling and Optimization Approaches

- **Nonlinear least squares and Gauss–Newton / Levenberg–Marquardt (LM)** are classical algorithms for fitting nonlinear models by minimizing squared residuals. :contentReference[oaicite:2]{index=2}  
- **LM** is widely used to train neural networks for load forecasting and other engineering problems because it interpolates between **gradient descent** and **Gauss–Newton** and often converges faster and more stably than either alone. :contentReference[oaicite:3]{index=3}  

However, in the literature, LM and Gauss–Newton are typically used:

- For **high-dimensional models** (e.g., neural networks), or  
- For **multi-step load forecasting** (predicting future consumption), rather than:
- A **small, low-parameter nonlinear time-of-day model** on a **single household** with a **systematic comparison of classical optimization algorithms** under minimal hyperparameter tuning.

---

## 2. Project Goal and Research Questions

### 2.1 Goal

Use a **low-dimensional nonlinear time-of-day model** to fit daily household power consumption from the UCI dataset and **compare classical optimization algorithms**:

- Gradient descent (GD)
- Gauss–Newton (GN)
- Levenberg–Marquardt (LM)

under a **nonlinear least-squares** objective.

### 2.2 Primary Research Questions

1. **Modeling question:**  
   For a single household, does a **6-parameter nonlinear time-of-day model** capture daily power usage **significantly better** than a simple linear/sinusoidal baseline?

2. **Optimization question:**  
   For this nonlinear least-squares objective:
   - Do **Gauss–Newton** and **Levenberg–Marquardt**:
     - Require **fewer iterations** and/or
     - Achieve **lower final error**  
     compared to **gradient descent**, when **all methods use the same basic line search and minimal hyperparameters**?

3. **Robustness question (secondary, if time allows):**  
   How sensitive is LM’s performance to the **single damping parameter** λ, when we use a fixed, simple update rule?

### 2.3 Novelty vs Borrowed

**Borrowed / Standard:**

- Dataset and basic domain: UCI household power consumption :contentReference[oaicite:4]{index=4}  
- Nonlinear least squares framework and the use of GN / LM for such problems :contentReference[oaicite:5]{index=5}  
- Interpretation of LM as a method that interpolates between gradient descent and Gauss–Newton :contentReference[oaicite:6]{index=6}  

**Novel in this project (within our scope):**

- A **very low-parameter** (6 parameters) **time-of-day nonlinear model** for a **single household’s daily load profile**, rather than complex forecasting models.
- A **controlled, notebook-based comparison** of **GD vs GN vs LM** on the **same real nonlinear LS problem**, adhering closely to the algorithms and notation from the course.
- A design that **minimizes hyperparameters and arbitrary choices**, so differences in performance can be attributed mostly to the **optimization algorithm**, not tuning.

---

## 3. Data and Preprocessing (Notebook 1)

### 3.1 Data Access

- Download the dataset from UCI ML Repository (text file with semicolon-separated values). :contentReference[oaicite:7]{index=7}  
- Load via `pandas.read_csv` with appropriate parsing of `Date` and `Time`.

### 3.2 Subsetting and Aggregation

We keep preprocessing **minimal and reproducible**:

1. **Select time window**
   - Choose a **single week** of continuous data (e.g., first week with minimal missing entries).
2. **Filter variable**
   - Use **`Global_active_power`** as the target series \(y_j\).
3. **Aggregate**
   - Resample to **15-minute averages** (or 10/30 minutes if convenient), leading to:
     - \( m \approx 7 \times 96 = 672\) points (for 7 days, 15-min intervals).
4. **Define time-of-day feature**
   - For each aggregated timestamp, compute:
     \[
     t_j \in [0, 24) \quad \text{(hour-of-day in decimal hours)}
     \]
5. **Handle missing values**
   - Drop rows with missing `Global_active_power` or impute via simple forward fill; be explicit in code.

Deliverable from Notebook 1:

- Clean DataFrame with columns: `timestamp`, `t_hour`, `y` (active power).

---

## 4. Modeling and Objective (Notebook 2)

### 4.1 Parametric Models

We use **two models**: one linear baseline, one nonlinear.

#### 4.1.1 Baseline (Linear Sinusoidal Model)

A basic periodic model with 24-hour period:

\[
\phi_{\text{lin}}(x; t)
    = a_0
    + a_1 \sin\left(\frac{2\pi t}{24}\right)
    + a_2 \cos\left(\frac{2\pi t}{24}\right)
\]

- Parameters: \( x = (a_0, a_1, a_2) \in \mathbb{R}^3\)
- This can be fitted by **linear least squares** for sanity checking.

#### 4.1.2 Nonlinear Time-of-Day Model (Project Focus)

We add a **decaying bump** component to capture asymmetric “after-peak” behavior:

\[
\phi(x; t)
    = a_0
    + a_1 \sin\left(\frac{2\pi t}{24}\right)
    + a_2 \cos\left(\frac{2\pi t}{24}\right)
    + b \exp\left(-\beta \cdot \max(0, t - t_0)\right)
\]

- Parameters:
  \[
  x = (a_0, a_1, a_2, b, \beta, t_0) \in \mathbb{R}^6
  \]
- Nonlinearity comes from **\(\beta\)** and **\(t_0\)** in the exponent.

### 4.2 Residuals and Nonlinear Least Squares

For each observation \(j = 1, \dots, m\):

- Residual:
  \[
  r_j(x) = \phi(x; t_j) - y_j
  \]
- Residual vector:
  \[
  r(x) =
    \begin{bmatrix}
    r_1(x) \\ \vdots \\ r_m(x)
    \end{bmatrix}
    \in \mathbb{R}^m
  \]
- Objective:
  \[
  f(x) = \frac{1}{2} \sum_{j=1}^m r_j(x)^2
       = \frac{1}{2} \|r(x)\|_2^2
  \]

This is exactly the **nonlinear least-squares** form from the course notes.

---

## 5. Derivatives and Optimization Problem

### 5.1 Jacobian of Residuals

Define the **Jacobian of residuals**:

\[
J_r(x) =
\begin{bmatrix}
\frac{\partial r_1(x)}{\partial x_1} & \dots & \frac{\partial r_1(x)}{\partial x_6}\\
\vdots & & \vdots \\
\frac{\partial r_m(x)}{\partial x_1} & \dots & \frac{\partial r_m(x)}{\partial x_6}
\end{bmatrix}
\in \mathbb{R}^{m \times 6}
\]

For each \(j\), recall \(r_j(x) = \phi(x; t_j) - y_j\), so:

\[
\frac{\partial r_j(x)}{\partial x_k} = \frac{\partial \phi(x; t_j)}{\partial x_k}
\]

Let:
- \(s_j = \sin(2\pi t_j / 24)\)
- \(c_j = \cos(2\pi t_j / 24)\)
- \(u_j = \max(0, t_j - t_0)\)
- \(E_j = \exp(-\beta u_j)\)

Then the partial derivatives of \(\phi\) are:

- \(\dfrac{\partial \phi}{\partial a_0} = 1\)
- \(\dfrac{\partial \phi}{\partial a_1} = s_j\)
- \(\dfrac{\partial \phi}{\partial a_2} = c_j\)
- \(\dfrac{\partial \phi}{\partial b}   = E_j\)
- \(\dfrac{\partial \phi}{\partial \beta} = - b\, u_j\, E_j\)
- \(\dfrac{\partial \phi}{\partial t_0} =
  \begin{cases}
    b\, \beta\, E_j & \text{if } t_j > t_0\\
    0               & \text{if } t_j \leq t_0
  \end{cases}
\)

(For \(t_j = t_0\), derivative w.r.t. \(t_0\) is not well-defined; in practice we can treat it as 0. This affects at most a measure-zero set.)

### 5.2 Gradient and Gauss–Newton Approximation

From nonlinear LS theory (course notes):

- Gradient:
  \[
  \nabla f(x)
    = J_r(x)^\top\, r(x) \in \mathbb{R}^{6}
  \]
- Exact Hessian:
  \[
  \nabla^2 f(x) = J_r(x)^\top J_r(x)
    + \sum_{j=1}^m r_j(x)\, \nabla^2 r_j(x)
  \]
- **Gauss–Newton approximation** (ignores second term):
  \[
  B(x) \approx J_r(x)^\top J_r(x)
  \]

Our **optimization problem** is:

\[
\min_{x \in \mathbb{R}^6} f(x)
   = \frac{1}{2} \|r(x)\|_2^2
\]

with no explicit constraints.

---

## 6. Algorithms (Notebook 3)

All algorithms operate on the same objective \(f(x)\) and use derivatives as defined above.

We keep **hyperparameters minimal and fixed**:

- Backtracking Armijo line search:
  - \(c = 10^{-4}\)
  - \(\rho = 0.5\)
- Gradient norm tolerance:
  - \(\varepsilon = 10^{-6}\)
- Maximum iterations:
  - e.g., \(k_{\max} = 200\)

### 6.1 Gradient Descent (GD)

**Direction:**

\[
p_k^{GD} = - \nabla f(x_k) = - J_r(x_k)^\top\, r(x_k)
\]

**Backtracking line search (Armijo condition):**

Given \(x_k\), direction \(p_k\), initial step \(\bar{\alpha} = 1\):

1. Set \(\alpha \leftarrow \bar{\alpha}\)
2. While
   \[
   f(x_k + \alpha p_k) > f(x_k) + c \alpha\, \nabla f(x_k)^\top p_k
   \]
   set \(\alpha \leftarrow \rho \alpha\)
3. Accept \(\alpha_k = \alpha\)

**Update:**

\[
x_{k+1} = x_k + \alpha_k\, p_k^{GD}
\]

**Stopping criteria:**

- If \(\|\nabla f(x_k)\|_2 \le \varepsilon\) or \(k \ge k_{\max}\).

---

### 6.2 Gauss–Newton (GN)

**Linear system at iteration k:**

\[
J_r(x_k)^\top\, J_r(x_k)\, p_k^{GN}
   = - J_r(x_k)^\top\, r(x_k)
\]

- Solve for \(p_k^{GN} \in \mathbb{R}^6\) (e.g. via Cholesky if matrix is well-conditioned).

**Line search:**

- Same backtracking Armijo procedure as GD, with \(p_k = p_k^{GN}\).

**Update:**

\[
x_{k+1} = x_k + \alpha_k\, p_k^{GN}
\]

**Stopping criteria:**

- Same as GD.

Note: this is the **Gauss–Newton step** for nonlinear LS, using only \(J_r\) and \(r\).

---

### 6.3 Levenberg–Marquardt (LM)

LM modifies the GN system by adding a **damping term**:

**Damped system at iteration k:**

\[
\big(J_r(x_k)^\top\, J_r(x_k) + \lambda_k I\big)\, p_k^{LM}
   = - J_r(x_k)^\top\, r(x_k)
\]

- \(\lambda_k \ge 0\) is a scalar.
- When \(\lambda_k \to 0\), LM ≈ GN. When \(\lambda_k\) is large, LM behaves closer to gradient descent. :contentReference[oaicite:8]{index=8}  

To **minimize hyperparameters**, we use a simple fixed rule:

- Initialize:
  - \(\lambda_0 = 10^{-3}\)
  - Factor: \(\eta = 10\)

At each iteration:

1. Compute tentative step \(p_k^{LM}\) from the damped system.
2. Evaluate **actual reduction**:
   \[
   \Delta f_{\text{actual}}
     = f(x_k) - f(x_k + p_k^{LM})
   \]
3. Evaluate **predicted reduction** (using GN quadratic model):
   \[
   \Delta f_{\text{pred}}
    = -\left(\nabla f(x_k)^\top p_k^{LM}
             + \frac{1}{2} {p_k^{LM}}^\top
               J_r(x_k)^\top J_r(x_k) p_k^{LM}
       \right)
   \]
4. Compute ratio:
   \[
   \rho_k = \frac{\Delta f_{\text{actual}}}{\Delta f_{\text{pred}}}
   \]
5. Update:
   - If \(\rho_k > 0\) (step helped; model is locally reasonable):
     - Accept the step: \(x_{k+1} = x_k + p_k^{LM}\)
     - Decrease damping: \(\lambda_{k+1} = \lambda_k / \eta\)
   - Else (\(\rho_k \le 0\)):
     - Reject step: \(x_{k+1} = x_k\)
     - Increase damping: \(\lambda_{k+1} = \lambda_k \cdot \eta\)

**Stopping criteria:**

- As before: \(\|\nabla f(x_k)\|_2 \le \varepsilon\) or \(k \ge k_{\max}\).

This is a **simplified LM** scheme consistent with the classical description of LM as a method that interpolates between gradient descent and Gauss–Newton via the damping parameter. :contentReference[oaicite:9]{index=9}  

---

## 7. Experimental Design (Notebook 3–4)

We want a **sequential, easy-to-complete** workflow:

### Notebook 1 — Data Prep

- Load UCI dataset.
- Filter 1 week; aggregate to 15-minute averages.
- Produce clean table with `t_hour` and `y`.

### Notebook 2 — Model and Derivatives

- Implement:
  - `phi_linear(x, t)`, `phi_nonlinear(x, t)`
  - Residual vector `r(x)`
  - Jacobian `J_r(x)` using the analytic formulas above.
- Verify derivatives with a simple finite-difference check (small subset).

### Notebook 3 — Optimization Algorithms

For the **nonlinear model**:

1. Implement:
   - `gradient_descent(f, grad_f, x0)`
   - `gauss_newton(r, Jr, x0)`
   - `levenberg_marquardt(r, Jr, x0)`
   all using the **same**:
   - Armijo backtracking line search (GD, GN),
   - Damping rule (LM) as specified.
2. Fix:
   - Same initial guess \(x_0\) for all methods (e.g. small random or simple heuristic).
3. Log per-iteration:
   - \(f(x_k)\)
   - \(\|\nabla f(x_k)\|_2\)
   - Step norms \(\|p_k\|\)
   - Number of line search backtracking steps (GD, GN)
   - \(\lambda_k\) (LM)

### Notebook 4 — Evaluation and Visualization

1. **Model fit quality**
   - Final training MSE for each method:
     \[
     \text{MSE} = \frac{2}{m} f(x^*)
     \]
   - Plot:
     - true load \(y_j\) vs fitted \(\phi(x^*; t_j)\) over one day.
2. **Optimization performance**
   - Plot \(f(x_k)\) vs iteration for GD, GN, LM.
   - Plot \(\|\nabla f(x_k)\|_2\) vs iteration.
   - Report:
     - Iterations until convergence,
     - Total evaluations of \(f\) and \(J_r\),
     - (Optionally) wall-clock time.

3. **Baseline comparison**
   - Fit linear sinusoidal model via standard linear least squares.
   - Compare its MSE with nonlinear model’s MSE (using any of the optimization methods).

---

## 8. What We Expect to Learn

- Whether a **6-parameter nonlinear time-of-day model** is sufficient to capture key daily load patterns for a single household.
- How **gradient descent, Gauss–Newton, and Levenberg–Marquardt** behave on a **real nonlinear least-squares problem**:
  - Convergence speed,
  - Robustness to initial conditions,
  - Sensitivity to the single damping parameter in LM.
- How leveraging structure (Jacobian-based methods) can provide **practical benefits over plain gradient descent** when the problem has a **least-squares structure**, as emphasized in the course.

The project directly exercises:

- Nonlinear least squares,
- Jacobians and Gauss–Newton,
- Simple trust-region-like reasoning (via LM),
- Line search methods and convergence diagnostics,

all on a **public, real-world dataset** with minimal hyperparameters and clear, reproducible equations.

