# EmpiricalDynamics: Comprehensive Documentation

[![CRAN Status](https://www.r-pkg.org/badges/version/EmpiricalDynamics)](https://cran.r-project.org/package=EmpiricalDynamics)
[![R Package](https://img.shields.io/badge/R-Package-blue.svg)](https://www.r-project.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Julia Backend](https://img.shields.io/badge/Julia-Backend-green.svg)](https://julialang.org/)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Installation](#2-installation)
3. [Theoretical Foundations](#3-theoretical-foundations)
   - 3.1 [Recovery Tests: Epistemological Framework](#31-recovery-tests-epistemological-framework)
   - 3.2 [Ordinary Differential Equations (ODEs)](#32-ordinary-differential-equations-odes)
   - 3.3 [Stochastic Differential Equations (SDEs)](#33-stochastic-differential-equations-sdes)
4. [Workflow Overview](#4-workflow-overview)
5. [Numerical Differentiation](#5-numerical-differentiation)
   - 5.1 [Total Variation Regularization (TVR)](#51-total-variation-regularization-tvr)
   - 5.2 [Alternative Methods](#52-alternative-methods)
   - 5.3 [Automatic Method Selection](#53-automatic-method-selection)
6. [Visual Exploration](#6-visual-exploration)
7. [Equation Discovery](#7-equation-discovery)
   - 7.1 [Automated Symbolic Search](#71-automated-symbolic-search)
   - 7.2 [Theory-Guided Fitting](#72-theory-guided-fitting)
   - 7.3 [Julia Backend Integration](#73-julia-backend-integration)
8. [Residual Analysis and SDE Construction](#8-residual-analysis-and-sde-construction)
   - 8.1 [Diagnostic Tests](#81-diagnostic-tests)
   - 8.2 [Diffusion Modeling](#82-diffusion-modeling)
   - 8.3 [Iterative GLS Estimation](#83-iterative-gls-estimation)
9. [Validation Framework](#9-validation-framework)
   - 9.1 [Cross-Validation](#91-cross-validation)
   - 9.2 [Trajectory Simulation](#92-trajectory-simulation)
   - 9.3 [Qualitative Behavior Analysis](#93-qualitative-behavior-analysis)
10. [Output and Reporting](#10-output-and-reporting)
11. [Recovery Test Suite](#11-recovery-test-suite)
    - 11.1 [ODE Recovery: Lorenz System](#111-ode-recovery-lorenz-system)
    - 11.2 [SDE Recovery: GLS Iterative with Quadratic Variation Diffusion](#112-sde-recovery-gls-iterative-with-quadratic-variation-diffusion)
12. [Best Practices](#12-best-practices)
13. [References](#13-references)

---

## 1. Introduction

The `EmpiricalDynamics` package provides a complete workflow for discovering differential equations from time series data. This approach, commonly referred to as *equation discovery* or *symbolic regression for dynamics*, enables researchers to uncover the mathematical laws governing observed phenomena directly from empirical observations.

The package implements a rigorous six-step workflow:

| Step | Description |
|------|-------------|
| **1. Preprocessing** | Compute numerical derivatives from noisy time series |
| **2. Exploration** | Visual analysis to identify functional relationships |
| **3. Symbolic Search** | Discover equation structure automatically |
| **4. Residual Analysis** | Construct stochastic differential equations (SDEs) |
| **5. Validation** | Cross-validation, trajectory simulation, qualitative checks |
| **6. Output** | Generate publication-ready reports and LaTeX equations |

---

## 2. Installation

### From CRAN

```r
install.packages("EmpiricalDynamics")
```

### From Local Source

```r
install.packages("EmpiricalDynamics", repos = NULL, type = "source")
```

### Using devtools

```r
devtools::install_github("IsadoreNabi/EmpiricalDynamics")
```

### Julia Backend Setup (Optional but Recommended)

For large-scale symbolic regression, the Julia backend provides significant performance improvements:

```r
# One-time setup
setup_julia_backend()

# Configure threads
Sys.setenv(JULIA_NUM_THREADS = as.character(max(1, parallel::detectCores() - 1)))
```

---

## 3. Theoretical Foundations

### 3.1 Recovery Tests: Epistemological Framework

> **Definition (Recovery Tests)**
>
> A **recovery test** (also termed *ground-truth validation* or *synthetic benchmark*) constitutes an epistemological and methodological validation strategy wherein the researcher designs *a priori* a known mathematical construct or theoretical structure (the "ground truth") to generate synthetic data. These data are subsequently supplied to the algorithm under conditions of strict "blindness" regarding their generating laws.

#### Formal Statement

Let $\mathcal{M}^{\ast}$ denote the true data-generating mechanism with functional form $f^{\ast}(\mathbf{x}; \boldsymbol{\theta}^{\ast})$. The recovery test procedure consists of:

1. **Generation Phase**: Simulate observations from:

$$\lbrace(\mathbf{x}_i, y_i)\rbrace_{i=1}^n, \quad y_i = f^{\ast}(\mathbf{x}_i; \boldsymbol{\theta}^{\ast}) + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{D}(\sigma)$$

2. **Recovery Phase**: Apply the discovery algorithm $\mathcal{A}$ to obtain $\hat{f}(\mathbf{x}; \hat{\boldsymbol{\theta}})$

3. **Evaluation Phase**: Assess structural and parametric recovery via metrics:

$$R^2_{\text{structural}} = 1 - \frac{\sum_i \left(f^{\ast}(\mathbf{x}_i; \boldsymbol{\theta}^{\ast}) - \hat{f}(\mathbf{x}_i; \hat{\boldsymbol{\theta}})\right)^2}{\sum_i \left(f^{\ast}(\mathbf{x}_i; \boldsymbol{\theta}^{\ast}) - \bar{f}^{\ast}\right)^2}$$

#### Epistemological Implications

This procedure resolves uncertainty regarding the **structural identification capacity** of the methodology by verifying whether the system can rediscover and faithfully reconstruct the underlying functional logic solely from observational evidence. This provides evidence — though not absolute guarantee — that detected patterns are not statistical artifacts or noise memorization.

**Critical Caveats:**

| Aspect | Implication |
|--------|-------------|
| **Necessary Condition** | Recovery tests establish structural recovery as a necessary but not sufficient condition for genuine causal inference |
| **Irreducible Uncertainties** | Spurious correlations, unobserved confounders, and unanticipated assumption violations remain possible |
| **Sensitivity Analysis** | Permits evaluation of method sensitivity to sample size $n$, noise level $\sigma$, and model complexity |
| **Simulation-to-Reality Gap** | The transition from simulated to real data necessarily preserves an irreducible gap — since it is impossible to anticipate all ways reality may differ from imagination — although the degree of this insufficiency can be substantially reduced through rigorous experimental design |

**Design Principle:** The more diverse, noisy, and "agnostic" with respect to assumptions the synthetic data employed, the greater the accumulated evidence toward realistic conditions.

### 3.2 Ordinary Differential Equations (ODEs)

An ordinary differential equation describes the evolution of a state variable $Z(t)$ according to:

$$\frac{dZ}{dt} = f(Z, \mathbf{X}; \boldsymbol{\theta})$$

where:
- $Z(t)$ is the endogenous state variable
- $\mathbf{X}(t)$ represents exogenous forcing variables
- $\boldsymbol{\theta}$ is the parameter vector
- $f(\cdot)$ is the drift function to be discovered

**Example: Logistic Growth**

$$\frac{dZ}{dt} = rZ\left(1 - \frac{Z}{K}\right)$$

with growth rate $r$ and carrying capacity $K$.

### 3.3 Stochastic Differential Equations (SDEs)

When systems exhibit intrinsic randomness, the appropriate model is an Itô stochastic differential equation:

$$dZ_t = f(Z_t, \mathbf{X}_t; \boldsymbol{\theta})\,dt + g(Z_t, \mathbf{X}_t; \boldsymbol{\phi})\,dW_t$$

where:
- $f(\cdot)$ is the **drift function** (deterministic component)
- $g(\cdot)$ is the **diffusion function** (stochastic intensity)
- $W_t$ is a standard Wiener process (Brownian motion)
- $dW_t \sim \mathcal{N}(0, dt)$

**Discrete Approximation (Euler-Maruyama):**

$$Z_{t+\Delta t} = Z_t + f(Z_t, \mathbf{X}_t)\,\Delta t + g(Z_t, \mathbf{X}_t)\sqrt{\Delta t}\;\xi_t, \quad \xi_t \sim \mathcal{N}(0,1)$$

---

## 4. Workflow Overview

```
Raw Data Z(t)
    │
    ▼
Compute dZ/dt  ──►  TVR / Spline / Savgol / FD
    │
    ▼
Explore Dynamics
    │
    ├──►  Symbolic Search  ──►  f̂(Z, X)
    │                              │
    ▼                              ▼
Residual Analysis  ──►  Estimate Diffusion
    │                         │
    ▼                         ▼
Validate (Cross-Validation)
    │
    ▼
Simulate Trajectory
    │
    ▼
Report Output
```

---

## 5. Numerical Differentiation

Computing reliable derivatives from noisy data is the critical first step. The package offers several methods optimized for different data characteristics.

### 5.1 Total Variation Regularization (TVR)

**Recommended for most applications**, especially economic data with trends and structural breaks.

TVR solves the optimization problem:

$$\hat{\dot{Z}} = \underset{\dot{Z}}{\arg\min} \left\lVert Z - \int_0^t \dot{Z}(\tau)\,d\tau \right\rVert_2^2 + \lambda \lVert\Delta \dot{Z}\rVert_1$$

where:
- The first term ensures reconstruction fidelity
- The second term (total variation penalty) promotes piecewise smoothness
- $\lambda$ controls the regularization strength

#### Solver Architecture (v0.1.3+)

Starting with version 0.1.3, the TVR implementation incorporates several robustness layers:

**Internal Rescaling.** The optimization problem is internally rescaled by dividing $Z_{\text{centered}}$ by its standard deviation $s_Z$, bringing all values to $O(1)$. This ensures that solver tolerances are well-calibrated regardless of the data scale. The rescaling is algebraically exact — results are identical to the unscaled problem, but solvers converge more reliably.

**Cascading Solver Chain.** A chain of solvers with diverse algorithmic families is tried in order:

| Priority | Solver | Algorithm | Strengths |
|----------|--------|-----------|-----------|
| 1st | **CLARABEL** (default) | Interior point | High precision, robust convergence |
| 2nd | **SCS** | Conic ADMM | Handles large-scale problems |
| 3rd | **OSQP** | QP ADMM | Fast per-iteration, widely available |

If the preferred solver achieves `"optimal"` status, the chain stops. If it returns `"optimal_inaccurate"`, the solution is saved but the chain continues seeking a better result. Only if all solvers fail does the function raise an error.

**Solver Status Interpretation:**
- `"optimal"`: The solver converged within its tolerances. Results are reliable.
- `"optimal_inaccurate"`: The solver found a solution but did not meet strict tolerance criteria. For TVR this rarely affects derivative quality in a perceptible way, because internal rescaling keeps the problem well-conditioned. If degradation is observed, try a different preferred solver or adjust lambda manually.

```r
# Default: uses CLARABEL with automatic lambda selection
deriv_tvr <- compute_derivative(
  Z = data$Z,
  t = data$time,
  method = "tvr",
  lambda = "auto",
  solver = "clarabel"  # Default since v0.1.3
)

# Plot diagnostic
plot_tvr_diagnostic(deriv_tvr)
```

#### Lambda Cross-Validation

The `select_lambda_cv_tvr()` function evaluates a grid of 30 lambda candidates using the same rescaling and solver chain. A consolidated status message is emitted at the end:

```
Lambda CV: 30/30 optimal, 0/30 inaccurate, 0/30 failed
Lambda selected automatically: 2.2122e+00
```

#### TVR and Stochastic Differential Equations

> **Important:** TVR penalizes total variation of the derivative, which effectively smooths out high-frequency components. In SDEs, the diffusion signature lives in those high-frequency residuals. As a consequence, the better TVR estimates the drift, the more it removes the information needed to recover the diffusion coefficient from residuals. For SDE applications, use `estimate_diffusion_qv()` (quadratic variation) to estimate diffusion directly from increments rather than from TVR residuals. See [Section 8.2](#82-diffusion-modeling) for details.

### 5.2 Alternative Methods

| Method | Use Case | Parameters |
|--------|----------|------------|
| **Savitzky-Golay** | Smooth data, preserve peaks | `p` (polynomial order), `n` (window) |
| **Smoothing Spline** | High noise, smooth underlying signal | `spar` |
| **Finite Differences** | Clean data, fast computation | — |
| **Spectral** | Periodic data only (Gibbs phenomenon warning) | — |

```r
# Savitzky-Golay filter
deriv_sg <- compute_derivative(Z, time, method = "savgol", p = 3, n = 11)

# Smoothing spline
deriv_spline <- compute_derivative(Z, time, method = "spline")

# Finite differences
deriv_fd <- compute_derivative(Z, time, method = "finite_diff")

# Spectral (periodic data ONLY)
deriv_spec <- compute_derivative(Z, time, method = "spectral")
```

### 5.3 Automatic Method Selection

```r
# Get recommendation based on data characteristics
suggestion <- suggest_differentiation_method(data$Z, data$time)
print(suggestion)

# Compare all methods visually
compare_differentiation_methods(data$Z, data$time)

# Diagnose sampling frequency
diagnose_sampling_frequency(data$Z, data$time)
```

---

## 6. Visual Exploration

Before formal fitting, visual exploration identifies potential functional relationships:

```r
# Comprehensive exploration
exploration <- explore_dynamics(
  data = data,
  response = "dZ",
  predictors = c("Z", "X", "Y")
)

# View automated suggestions
print(exploration$suggestions)

# Individual diagnostic plots
plot_phase_1d(data, x = "Z", y = "dZ")
plot_bivariate(data, x = "Z", y = "dZ")
plot_surface_3d(data, x1 = "Z", x2 = "X", y = "dZ")
```

### What changed in v0.1.10: the winning fit is published, not just its name

For each predictor `explore_dynamics()` estimates a linear, a quadratic and a cubic
model, compares them by AIC and picks one. Until v0.1.10 it stored only the winner's
**name** (`nonlin_<pred>`) and the correlation, and discarded the three fitted objects
on the next iteration of the loop. A caller was therefore told *that* a relation is
curved and never *how* — which is enough to describe a shape and not enough to ask
anything of it.

The question that motivated the change makes the gap concrete: **is the fitted curve
monotone over the range that was actually observed?** That is a different question
from whether it is curved, since a quadratic can rise throughout its observed range or
turn inside it, and it cannot be answered from a name.

The winning fit is now published under `fit_<pred>`:

```r
exploration <- explore_dynamics(data, response = "dZ", predictors = c("Z", "X", "Y"))

exploration$fit_Z$form             # "linear", "quadratic" or "cubic"
exploration$fit_Z$degree           # 1, 2 or 3
exploration$fit_Z$coefficients     # ascending powers of the predictor
exploration$fit_Z$predictor_range  # the range over which it was estimated
exploration$fit_Z$aic              # the three compared values, not just the winner's
```

**Nothing new is estimated.** What changes is that what was already computed survives
the loop. The three AIC values travel together on purpose: a selection reported without
the values it selected among is a verdict whose margin the reader cannot see.

**A caveat that belongs with the number.** The AIC comparison labels a genuinely linear
relation "linear" about 78 % of the time in the package's own simulations, so `form` is
a selection and not a measurement. Use `aic` to see how close the contest was before
building on the label.

---

### What changed in v0.1.12: four verdicts that were never measured

**A tertile that was never fitted voted in the saturation test.** The slope
vector was initialised with `numeric(3)`, so a group of five points or fewer --
or of none at all, which the equal-width fallback grouping can produce --
entered the monotonicity comparison with a slope of exactly `0`. The guard was
`!any(is.na(slopes))`, which catches only the rarer zero-variance case.
Measured on group sizes 48/8/1, the slopes entering the test were
`(2.7154, 2.3525, 0.0000)` against the honest `(2.7154, 2.3525, NA)`, and the
function announced "Possible saturation/logistic behavior" where the honest
computation says nothing -- into `suggestions`, which is what a user reads to
choose a functional form. An unfitted group is now `NA`.

**`include` as a subset was a hard error.** The documented call
`include = c("timeseries", "phase")` raised `'length = 2' in coercion to
'logical(1)'` on every R from 4.3 onward, because the code asked
`include == "all" || "phase" %in% include`. It now works, and a name outside
the set is an error rather than a block that quietly does not run.

**With no time-like column a broken plot was handed back.** Auto-detection ends
in `intersect(candidates, names(data))[1]`, which is `NA_character_` and not
`NULL` when nothing matches, while the guard downstream tests `is.null()`. A
ggplot was built around `.data[[NA_character_]]`, and ggplot2 does not evaluate
aesthetics until the plot is drawn, so the function returned normally and the
error surfaced later, far from its cause.

**Interaction pairs that were not significant left no trace.** The p-value was
stored inside the significance test, so a pair tested and found flat could not
be told from a pair never tested, and on additive data `statistics` came back
empty. Every pair tested is now recorded. The 0.05 threshold is fixed and
**uncorrected for multiplicity** -- six predictors means fifteen tests, and a
probability near 0.54 of at least one spurious announcement under the null --
which is now documented, with all p-values returned so a caller can apply the
correction they can defend.

---

## 7. Equation Discovery

### 7.1 Automated Symbolic Search

The genetic algorithm performs symbolic regression to discover equation structure:

```r
search_result <- symbolic_search(
  data = data,
  response = "dZ",
  predictors = c("Z", "X"),
  backend = "r_genetic",
  max_complexity = 15,
  n_generations = 50,
  population_size = 100,
  n_runs = 3
)

# View Pareto front (complexity vs. fit)
plot_pareto_front(search_result)

# Select best equation by criterion
best_eq <- select_equation(search_result, criterion = "bic")
```

**Selection Criteria:**

| Criterion | Formula | Description |
|-----------|---------|-------------|
| **AIC** | $-2\log L + 2k$ | Akaike Information Criterion |
| **BIC** | $-2\log L + k\log n$ | Bayesian Information Criterion |
| **MDL** | Minimum Description Length | Complexity-penalized |

### 7.2 Theory-Guided Fitting

When theoretical forms are known, direct fitting is more reliable:

```r
# Fit a specific functional form
equation <- fit_specified_equation(
  "alpha + beta * Z + gamma * Z^2 + delta * X",
  data = data,
  derivative_col = "dZ",
  method = "levenberg-marquardt",
  start = list(alpha = 0, beta = 1, gamma = -0.01, delta = 0.5)
)

summary(equation)
print(coef(equation))
```

### 7.3 Julia Backend Integration

For large-scale symbolic regression, the Julia backend leverages `SymbolicRegression.jl`:

```r
# Initialize Julia environment
Sys.setenv(JULIA_NUM_THREADS = as.character(max(1, parallel::detectCores() - 1)))
julia <- julia_setup()
julia_source("path/to/symbolic_backend.jl")

# Run symbolic search
results <- julia_call(
  "run_symbolic_search_robust",
  "data.csv",           # Data file
  "dZ",                 # Response variable
  c("X", "Z", "sinX"),  # Predictors
  as.integer(20),       # Max complexity
  as.integer(600),      # Iterations
  0.0002,               # Parsimony coefficient
  ""                    # Additional options
)
```

**Julia Backend Configuration Parameters:**

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `complexity` | Maximum expression tree size | 15–25 |
| `iterations` | Number of evolutionary iterations | 400–1000 |
| `parsimony` | Complexity penalty weight | 0.0001–0.001 |

---

## 8. Residual Analysis and SDE Construction

### 8.1 Diagnostic Tests

After fitting the drift function, residual diagnostics assess model adequacy:

```r
# Compute residuals
resid <- compute_residuals(equation, data, "dZ")

# Run comprehensive diagnostic suite
diag <- residual_diagnostics(
  residuals = resid,
  data = data,
  predictors = c("X", "Z"),
  max_lag = 20,
  plot = TRUE
)

print(diag)
```

**Statistical Tests:**

| Test | Null Hypothesis | Detects |
|------|-----------------|---------|
| **Ljung-Box** | No autocorrelation | Serial dependence |
| **ARCH-LM** | Homoscedastic errors | Conditional heteroscedasticity |
| **Breusch-Pagan** | Constant variance | Heteroscedasticity vs predictors |
| **Jarque-Bera** | Normality | Non-normal residuals |
| **Runs Test** | Randomness | Systematic patterns |

### 8.2 Diffusion Modeling

The package provides two approaches for estimating the diffusion coefficient $g(\cdot)$ of an SDE.

#### Quadratic Variation (Recommended for SDE, v0.1.3+)

The `estimate_diffusion_qv()` function estimates $g(\cdot)$ directly from the realized quadratic variation of increments, without relying on derivative residuals:

$$\frac{(\Delta Z)^2}{\Delta t} \approx g^2(X) + O(\Delta t)$$

This method is **recommended when TVR is used for derivatives**, because TVR smooths out the high-frequency components that carry the diffusion signature. Quadratic variation bypasses this entirely by working with the raw increments.

```r
# Estimate diffusion via quadratic variation
diff_qv <- estimate_diffusion_qv(
  Z = data$Z,
  t = data$time,
  predictors = c("X", "absX"),
  data = data,
  method = "linear",
  smooth_window = 21  # Rolling median window (must be odd)
)

# Predict diffusion values
g_hat <- predict(diff_qv, newdata = data)
```

The raw per-step estimates $(\Delta Z)^2 / \Delta t$ are noisy (each is a single chi-squared realization), so a rolling median is applied internally before fitting the model.

#### Residual-Based Estimation (Classical Approach)

The classical approach models the conditional variance from drift residuals:

```r
# Model conditional variance from residuals
var_model <- model_conditional_variance(
  residuals = resid,
  data = data,
  predictors = c("Z"),
  method = "linear",       # or "quadratic", "symbolic", "gam", "constant"
  transform = "absolute"   # or "squared", "log_squared"
)

# Construct complete SDE
sde <- construct_sde(
  drift = equation,
  diffusion = var_model,
  variable = "Z"
)

print(sde)
```

> **Note:** The residual-based approach works well when derivatives are computed with methods that preserve high-frequency structure (e.g., Savitzky-Golay, finite differences). When TVR is used, the residuals are over-smoothed and the diffusion signal is lost. In that case, use `estimate_diffusion_qv()` instead.

**Diffusion Estimation Methods Comparison:**

| Method | Source | Best When |
|--------|--------|-----------|
| **Quadratic variation** (`estimate_diffusion_qv`) | Raw increments $(\Delta Z)^2/\Delta t$ | TVR used for derivatives (default for SDE) |
| **Residual linear** (`model_conditional_variance`) | Drift residuals | Non-TVR derivatives, simple models |
| **Residual quadratic** | Drift residuals | Non-TVR derivatives, flexible models |
| **Residual symbolic** | Drift residuals | Maximum flexibility, non-TVR |

### 8.3 Iterative GLS Estimation

When heteroscedasticity is significant, iterative Generalized Least Squares (GLS) provides unbiased drift estimates:

**Algorithm:**

> **Input:** Data $(Z_i, \mathbf{X}_i, \dot{Z}_i)$ for $i = 1, \ldots, n$; tolerance $\epsilon$
>
> **Initialize:** $\hat{f}^{(0)} \leftarrow$ OLS estimate
>
> **For** $k = 1, 2, \ldots$ **do:**
> 1. $r_i^{(k)} \leftarrow \dot{Z}_i - \hat{f}^{(k-1)}(Z_i, \mathbf{X}_i)$
> 2. $\hat{g}^{(k)}(\cdot) \leftarrow \text{EstimateDiffusion}(|r^{(k)}|, Z, \mathbf{X})$
> 3. $w_i^{(k)} \leftarrow 1 / \hat{g}^{(k)}(Z_i, \mathbf{X}_i)^2$
> 4. $\hat{f}^{(k)} \leftarrow \text{WeightedSymbolicSearch}(\dot{Z}, Z, \mathbf{X}; w^{(k)})$
> 5. **If** $\| \hat{f}^{(k)} - \hat{f}^{(k-1)} \| < \epsilon$ **then break**
>
> **Final diffusion:** Estimate via quadratic variation (default) or residuals
>
> **Output:** $\hat{f}^{(k)}, \hat{g}^{(k)}$

Starting with v0.1.3, the `estimate_sde_iterative()` function supports two diffusion estimation methods for the final output:

```r
# Iterative GLS with quadratic variation diffusion (default)
sde <- estimate_sde_iterative(
  target = dZ,
  predictors = pred_data,
  data = data,
  initial_drift = drift_eq,
  max_iter = 8,
  tol = 1e-3,
  diffusion_method = "quadratic_variation",  # Default since v0.1.3
  Z = data$Z,
  t = data$time
)

# Or with classical residual-based diffusion
sde_residual <- estimate_sde_iterative(
  target = dZ,
  predictors = pred_data,
  data = data,
  initial_drift = drift_eq,
  diffusion_method = "residual"  # Classical approach
)
```

> **Note:** Within the GLS loop, residual-based weights are always used (only relative scale matters for weighting). The `diffusion_method` parameter controls only the **final** diffusion estimate returned in the SDE model object.

### What changed in v0.1.8: convergence, selection, and the weights

**The convergence test.** Until v0.1.8 step 5 above was implemented by comparing
the *named coefficients* of successive drift equations. An equation produced by
a symbolic search carries its constants as literals -- `(Z * Z) * 3.93`, not
`(Z * Z) * a` -- so it has no coefficients to compare, and the comparison
returned `Inf` even when handed the same equation twice. No positive tolerance
exceeds `Inf`, so the loop never broke early: it always ran to `max_iter`.

Convergence now requires **two** conditions at once:

1. the relative change of the **weighted deviance** -- the quantity the GLS loop
   is actually minimising, measured under the weights of the iteration rather
   than with an unweighted RMSE, and
2. the relative distance between **successive fitted functions**.

Either alone has a failure mode the other covers. On a production run the
objective moved 0.065% between two iterations whose predictions differed by
9.2%, while the structure changed and moved *away* from the known truth: a test
on the objective alone would have stopped there. A criterion that cannot be
evaluated, because a candidate predicts non-finite values, is reported as such
rather than standing in for a convergence that never arrives.

**Which iteration comes back.** The function used to return the last iteration.
It now returns the one chosen over the whole trajectory, and the rule was
settled by a pre-registered comparison over sixteen real trajectories against a
known truth rather than by argument. The default is
`selection = "blocked_cv"`: contiguous blocks -- these series have serial
dependence, and a randomly held-out point sits between its own neighbours --
with the constants **refitted** on the training blocks and the candidate scored
on the block held out. Refitting is what makes the split informative; without it
the equation is unchanged by the split and the held-out error is the in-sample
error cut into pieces. `selection = "deviance"` ranks by weighted deviance under
the final weights, and is what the default falls back to when no block can be
scored.

Note that candidate deviances from *different* iterations are not comparable
with one another: the GLS weights change every round, so each is computed on a
different scale. That is why the choice is made once at the end, under one set
of weights, and not kept as a running best.

**The returned `sde_model` now carries its own audit:** `converged`,
`converged_at`, `stop_reason` (`"converged"`, `"max_iter"` or `"non_finite"`),
`history` with one entry per iteration, `selected_iteration`,
`selection_scores`, `selection_criterion`, `selection_excluded` (candidates
dropped for predicting non-finite values) and `selection_is_in_sample`.
`converged` is now a recorded fact; it used to be inferred from the iteration
count, which made it always `FALSE`.

```r
sde <- estimate_sde_iterative(
  target = dZ, predictors = pred_data, data = data,
  max_iter = 8, tol = 1e-3,
  selection = "blocked_cv"   # default; "deviance" also available
)

sde$converged        # TRUE / FALSE, recorded rather than inferred
sde$stop_reason      # why the loop ended
sde$selected_iteration
length(sde$history)  # the whole trajectory is kept
```

**Weights in the Julia search.** `symbolic_search(backend = "julia")` accepted a
`weights` argument and did not use it: both Julia arms built the search from `X`
and `y` alone. Because `symbolic_search_weighted()` is what the GLS loop calls,
asking for a weighted fit could silently cancel the very step that produces the
weights. The weights now travel through a `Dataset`, verified on two halves
obeying different laws -- with weights of 1000 and 1e-6 the search recovers the
law of the heavy half rather than a compromise between them.

---

## 9. Validation Framework

### 9.1 Cross-Validation

**Critical:** Use **block cross-validation** for time series data, not random CV:

```r
cv <- cross_validate(
  equation,
  data = data,
  derivative_col = "dZ",
  k = 5,
  method = "block"  # Preserves temporal structure
)

print(cv)
plot(cv)
```

#### What changed in v0.1.12: what the figure measures, and on which rows

Five defects, all of the same family as the one repaired in v0.1.11 -- a well
formed number that means something other than what it says. **None of them
affects the recovery scripts**, which call `compute_derivative()` and
`symbolic_search()` and never touch cross-validation.

**`method = "rolling"` was not walk-forward.** The fold generator computed an
expanding training window and `cross_validate()` discarded it, training on
`setdiff(seq_len(n), test_idx)` -- everything outside the test block, the
future included. Measured at n = 50, k = 5, horizon = 1: fold 1 tested row 9
and trained on 41 rows that come after it, and 45 of the 50 rows were never
held out by any fold. Its windows could also run past the end of the data:
`create_rolling_folds(50, 5, 20)` returned indices up to 89 on 50 rows.

Each method now states its own training rows, the rolling test windows tile
the tail of the series, and the training set is shaped by a new argument:

```r
cv <- cross_validate(
  equation, data = data, response = "dZ", k = 5,
  method  = "rolling",
  horizon = 4,             # rows per test window
  window  = "expanding"    # or "rolling"; "sliding" is the same thing
)

cv$train_indices   # the rows each fold trained on -- for "rolling", the past alone
```

`"rolling"` and `"sliding"` name one method in two literatures; both are
accepted. `method = "block"` also stepped by `floor(n / k)` from row 1 and
truncated to k starts, so at n = 50, k = 3 rows 49 and 50 were held out by
nobody; the blocks now partition every row, and a `block_size` inconsistent
with `k` is refused with the arithmetic that refuses it instead of returning a
short list of folds that made the loop die with "subscript out of bounds".

**R-squared was measured against a benchmark that had seen the answers.**
`ss_tot` was taken around the mean of the *test* fold -- a constant computable
only once the held-out values are known, therefore unavailable to any
procedure being validated; a different quantity in every fold, so the average
over folds averaged incommensurable things; and exactly zero when the test
fold has one row, which is what `"rolling"` with the default horizon produces.
The per-fold R-squared came back `-Inf`, five times out of five.

It is now taken around the mean of each fold's **training** rows: the constant
a caller would have predicted without fitting anything. Two exact identities
follow, and both are asserted in the suite -- **a model that predicts the
training mean scores 0, and a perfect model scores 1**. Under the old
definition the first could not even be written. `r_squared_pooled` is added as
a ratio of sums rather than a mean of ratios, since `E[A/B]` is not
`E[A]/E[B]`.

**A fold that failed to refit was dropped in silence.** `na.rm = TRUE` on the
summaries meant a mean over the two folds that converged printed exactly like
a mean over five, `$k` still said five, and nothing in the object recorded the
failures. But a fold failing is a *result*: an optimiser that does not
converge on three training subsets out of five is reporting that the equation
is fragile, and averaging over the folds where it did converge is conditioning
on success.

| field | what it is |
| --- | --- |
| `mean_rmse`, `sd_rmse`, `mean_mae`, `mean_r_squared` | the k-fold figures. **`NA` unless all k folds produced one**, and `NA` propagates |
| `rmse_given_converged`, `mae_given_converged`, `r_squared_given_converged` | the same errors over the folds that refitted -- conditional, read with `prob_converged` |
| `prob_converged`, `n_folds_ok` | how much of the procedure succeeded |
| `rmse_with_fallback`, `r_squared_pooled_with_fallback` | the error of the **procedure**: a failed fold is scored at the naive benchmark, contributing exactly zero to the pooled R-squared |
| `failures` | each failure's message, named by fold; empty when nothing failed |
| `ss_res`, `ss_tot` | per fold, so a nearly degenerate benchmark is visible |

**A `glm` was cross-validated as a gaussian `lm`.** `inherits(equation, "lm")`
is `TRUE` for a `glm`, so it fell into the branch that refits with
`stats::lm()`: family and link discarded without a word. On a poisson fit the
reported RMSE was 2.9511, which is to four decimals what a gaussian `lm` gives;
a genuine poisson refit gives 2.6111. This is the same class-inheritance blind
spot v0.1.11 repaired in `analyze_fixed_points()`, in the other half of the
same file. A `glm` is now refitted as a `glm`; a fit carrying posterior draws
is refused with an `"ed_refit_substitutes_estimator"` condition rather than
refitted by maximum likelihood under the label of the fit handed in.

**Observation weights were validated, sliced per fold, and then dropped** by
the `lm` branch. Measured with weights of 1000 on five of sixty rows, the
cross-validated RMSE was identical to the last decimal with and without. Both
the `lm` and `glm` paths now refit under each fold's own training weights.

> **What the figure does and does not mean.** When the response is a
> numerically estimated derivative -- the usual case here -- the folds are not
> independent. `compute_derivative()` builds each `dZ[t]` from neighbouring
> rows: a window for `"savgol"` and `"spline"`, the whole series for `"tvr"`.
> A held-out row's response is therefore partly a function of training rows'
> predictors. This does not bias a comparison between candidate equations,
> which all receive the same favour, but the figure is **not** the error to
> expect on a fresh series, and least of all on a forecast, where the rows
> after `t` are not available to differentiate with. Recomputing the
> derivative inside each fold is what `refit_derivative` is reserved for, and
> it remains unimplemented.

### 9.2 Trajectory Simulation

Simulate trajectories from the discovered SDE and compare with observations:

```r
# Simulate from the SDE
sim <- simulate_trajectory(
  sde,
  initial_conditions = c(Z = data$Z[1]),
  times = data$time,
  n_sims = 100,
  method = "euler"  # or "milstein" for higher accuracy
)

# Plot with observed data
plot(sim, observed_data = data)

# Quantitative comparison
metrics <- compare_trajectories(sim, data, "time", "Z")
print(metrics)
```

### 9.3 Qualitative Behavior Analysis

Verify that discovered equations reproduce expected dynamical features:

```r
# Fixed point analysis
fps <- analyze_fixed_points(equation, "Z", range = c(-10, 150))
print(fps)

# Bifurcation analysis
bifurc <- analyze_bifurcations(
  equation, 
  variable = "Z",
  parameter = "K",
  param_range = c(50, 200)
)
plot(bifurc)

# Check against expected behavior
qual_check <- check_qualitative_behavior(
  equation, data, "Z",
  expected_features = list(
    n_fixed_points = 2,
    stability_pattern = c("unstable", "stable"),
    bounded = TRUE
  )
)
print(qual_check)
```

#### What changed in v0.1.14: a call that looked like a corroboration and corroborated nothing

The example above asks for `bounded = TRUE`. Until v0.1.14 that name was
**dropped in silence**. `check_qualitative_behavior()` honoured exactly two
names of `expected_features` -- `n_fixed_points` and `stability_pattern` --
and any other name fell through without an error, a warning or a trace in the
output:

```r
check_qualitative_behavior(fit, data = d, variable = "Z",
                           expected_features = list(bounded = TRUE))
#> Summary: 0/0 checks passed
```

Zero checks, reported as a success. The same silence covered every
misspelling: `stability_patern` lowered the number of checks without saying
which one went missing, so `1/1 passed` could not be told apart from
`1/2 passed` with a typo in the second. Access was by `$`, which partially
matches on lists, so `n_fixed_points_max = 2` was honoured as if the exact
name had been written. And the documentation had promised `bounded` and
`monotonicity` since the beginning; neither existed.

**The vocabulary is now closed and matched exactly.** The four names this
function checks are `n_fixed_points`, `stability_pattern`, `monotonicity` and
`bounded`; anything else is an error that names the vocabulary. Values are
validated too -- a `stability_pattern` naming a label the package never
reports could not have matched whatever the equation does. The number of
checks now equals the number of features requested, asserted before returning.
`validate_model()` validates the same list first thing, so a malformed
expectation is refused before the cross-validation is paid for.

**`bounded` is decided by algebra, not by a horizon.** The hard question --
over what horizon, from what initial condition, with what seed -- does not
arise. The check is intrinsically one-dimensional, and in one dimension the
invariance of an interval is decided exactly by the sign of the field at its
two ends:

> `bounded = TRUE` verifies that the field points **inward at both ends of the
> observed range**: `f(min) > 0` and `f(max) < 0`. Then no trajectory starting
> inside the observed range ever leaves it. Nothing is simulated, no horizon
> is chosen, no seed is drawn.

The range is the observed one, **unwidened**, and that is deliberate. Fixed
points are still searched over the range widened by 20%, which is right for
not missing a root near the edge; for boundedness the widened range gives the
wrong answer. On the textbook logistic `dZ/dt = 1.2 Z (1 - Z/1.5)` observed on
`[0.05, 1.9]`, the widened range dips below zero, where the field points away,
and `bounded` would answer FALSE about the standard example of a bounded
trajectory.

**Read what it claims.** Invariance of the observed range is *stronger* than
global boundedness and does not follow from it. Measured on four truths whose
answer is known in advance:

| truth | field at the min | field at the max | verdict |
| --- | --- | --- | --- |
| logistic `1.2 Z (1 - Z/1.5)` | **+0.058** | **−0.612** | **bounded** |
| exponential `0.5 Z` | +0.025 | **+0.948** | not bounded |
| explosive `Z^2` | +0.003 | **+3.612** | not bounded |
| cubic `−Z(Z−0.5)(Z−1.5)` | **−0.032** | −1.066 | not bounded |

The cubic is globally bounded, and the answer is still `FALSE`: from the low
end of a range observed above `0.5` the trajectory leaves that range on its
way to the fixed point at zero. That is what a function whose entire premise
is the range of the data can answer, and it is now stated in the
documentation rather than left implicit. An end that is itself a fixed point
leaves the flow neither entering nor leaving; the check declines to decide
instead of deciding against, and says so. The threshold it calls zero at is
the new `boundary_tol` argument, defaulting to `ed_derivative_step()`, so one
convention governs both.

**`monotonicity` was implemented rather than dropped from the documentation**:
the sign of the field over the observed range -- `"positive"`, `"negative"` or
`"none"` -- which is the monotonicity in time of every trajectory that stays
in that range. `"none"` is the answer whenever the range contains a fixed
point.

**One field, not two.** Both sign readings are taken from the field built by
the same constructor `analyze_fixed_points()` finds its roots with. A second
evaluator written for the sign questions would have been algebra over a
different object than the one the roots came from, and the two could have
disagreed without anything failing. Under a posterior every feature is decided
per draw and reported as the verdict most draws agreed on with the fraction
that held it, and ties break toward the weaker claim.

Two checks that used to disappear are back in the tally: an expected
`stability_pattern` with no fixed point found is a FAIL rather than an
omission, and `data` without the variable is refused instead of falling back
on the range `c(-10, 10)` -- a range nobody measured.

#### What changed in v0.1.11: a Bayesian fit is swept through its draws, and a substitution that does nothing is refused

`analyze_bifurcations()` varies a fitted coefficient by writing it into
`$coefficients` and evaluating the object through its own `predict()`. For an
`lm` the coefficients *are* the model, so the write reaches `predict()`. For an
`rstanarm` fit -- whose class is `stanreg, glm, lm`, deliberately, so that
generic code keeps working -- `$coefficients` is a posterior median, a *summary*
of the draws that `predict()` actually reads. The write was discarded in
silence, and the sweep returned a correctly shaped table with the same fixed
point at every parameter value. Measured on a quadratic fit sweeping `I(Z^2)`
over six values: the `lm` gave four distinct fixed points agreeing with
`polyroot()` to eight figures; the `stanreg` gave `6.794909` six times.

**The substitution is now verified rather than assumed.** Before the sweep runs,
the requested override must actually move the predictions somewhere on the
search grid -- checked after establishing that `predict()` is reproducible at
all, since a prediction that is not reproducible cannot testify about anything.
The check is on the object's *behaviour*, never on its class name, so it catches
any future class with the same property. Four typed conditions, all inheriting
from `ed_error`, name the causes apart:

| condition | what it means |
| --- | --- |
| `ed_substitution_ignored` | the object's `predict()` does not read `$coefficients` |
| `ed_substitution_inert` | the coefficient multiplies a term identically zero over the search range |
| `ed_uncertifiable_substitution` | draws are present but do not compose back into the object's own `predict()` |
| `ed_prediction_nondeterministic` | `predict()` does not return the same values twice |

`analyze_bifurcations()` raises these at once instead of recording `n_param`
copies of them in `$status`: they are properties of the object, not of the
parameter value.

**A fit carrying posterior draws is now served through them.** Objects are
recognised by whether they can produce a draws matrix covering their own
coefficients, and the route is certified against the object's own `predict()`
before it is used: the design matrix is rebuilt by the model's own terms --
`predvars`, `xlevels`, `contrasts`, so `I()` terms, factors and data-dependent
bases come out as fitted -- and the per-draw predictions must average back to
exactly what `predict()` returns, or the sweep is refused. `predict()` therefore
remains the referent it became in v0.1.9; what changed is that it now certifies
the evaluation instead of performing it.

##### Which counterfactual "move the coefficient to v" means

For a point estimate this is a clean substitution. For a posterior it is not,
and the reading is stated because anything printed downstream depends on it. The
coordinate is **set to `v` in every draw**, with the rest of the uncertainty left
exactly as estimated: the interventional reading, `do(beta = v)`. It is not the
conditional reading -- keeping only the draws that happen to agree with `v` --
because a bifurcation parameter is imposed rather than observed, because
conditioning would drag the other coefficients along their posterior correlation
and confound the sweep with a reweighting, and because it would run out of draws
at exactly the extreme parameter values a bifurcation diagram exists to visit.
Nor is it a collapse to a point estimate, which would return the `lm` answer
under a Bayesian label.

**So the answer at each parameter value is a distribution of fixed points, not a
number, and the returned shape differs.**

```r
fit <- rstanarm::stan_glm(dZ ~ I(Z) + I(Z^2), data = d)

bif <- analyze_bifurcations(
  fit, variable = "Z", parameter = "I(Z^2)",
  param_range = c(-0.30, -0.15), n_param = 6,
  z_range = c(0.5, 6),
  n_draws = 200,      # draws swept per parameter value
  interval = 0.9      # width of the reported posterior interval
)

bif$posterior        # TRUE -- the switch to read before anything else
bif$summary          # one row per parameter value per branch: this is what to print
bif$data             # raw per-draw rows, with a `draw` column
```

`$summary` carries `fixed_point` (the posterior median),
`fixed_point_lower`/`fixed_point_upper`, `stability`, `prob_stability`,
`n_fixed_points` and `prob_n_fixed_points`. **Print `prob_n_fixed_points`**: the
interval is computed only over the draws that agreed on *how many* fixed points
there are, and near a saddle-node that fraction falls. An interval published
without it reads as unconditional and is not.

> **`nrow(bif$data)` is not a count of fixed points.** It is fixed points times
> draws. `$status$n_fixed_points` is the count most draws agreed on, and
> `ed_consensus_fixed_points()` is exported to perform that reduction on the
> output of `analyze_fixed_points()` directly.

`check_qualitative_behavior()` compares an expected number of fixed points
against that modal count, not against the number of rows.

**For a point estimate -- `lm`, `glm`, `nls`, `symbolic_equation` -- nothing
about the returned shape changes.**

Two smaller repairs travel with this one. The `"exogenous_values"` and
`"coefficient_values"` attributes now accompany an empty result too; they were
attached only when a fixed point was found, so "no fixed point under `W = 2`"
came back without the record of what `W` was held at, and that statement is as
conditional as any other. And the gate that existed could not have caught the
defect above: it checked the shape and the types of the returned table, and the
table was correctly shaped. The suite now asserts that the fixed points **vary**
along the sweep, which is the whole content of the word "bifurcation".

#### What changed in v0.1.13: the differentiation step is a commitment, not an implementation detail

`analyze_fixed_points()` classifies a fixed point by the sign of the eigenvalue
it gets from a central difference, and the step of that difference was a bare
literal inside the function body. `ed_derivative_step()` now returns it, and
the eigenvalue routine calls that function instead of carrying its own number,
so there is a single source of truth.

```r
ed_derivative_step()
#> [1] 1e-06
```

**Why a number this small is worth exporting.** A caller that has an analytic
derivative of its own and wants to check it against the one returned here has
to know how far apart the two are allowed to be, and that separation follows
from the step: the truncation of a central difference is `h^2 f'''/6`. Without
the number the caller either skips the comparison or demands exactness, and
both are wrong -- the first tests nothing, the second fails on a correct
answer.

**What made it urgent.** A consumer had been recovering the literal by
deparsing `analyze_fixed_points()` and matching `eps <- <number>` against its
source. That is a dependency on a function body rather than on an interface,
and it broke silently in v0.1.12, when the literal moved into a helper the
function calls: the scrape found zero hits, the step came back `NA`, and the
two contrasts hanging off it defaulted in opposite directions -- one skipped
its check, the other took the allowance to be zero and rejected a backend
value that differed from a degenerate enclosure by rounding. Neither failure
announced itself.

Exporting the step makes changing it an API change from here on, which is
where a change of that kind belongs.

### 9.4 Comprehensive Validation

```r
validation <- validate_model(
  equation = equation,
  sde = sde,
  data = data,
  derivative_col = "dZ",
  variable = "Z",
  time_col = "time",
  cv_folds = 5,
  n_sims = 100,
  expected_features = list(n_fixed_points = 2)
)

print(validation)
plot(validation)
```

---

## 10. Output and Reporting

### LaTeX Equations

```r
# Convert to LaTeX
latex <- to_latex(equation, variable = "Z", precision = 4)
cat(latex)

# Full SDE in LaTeX
sde_latex <- to_latex(sde, variable = "Z")
cat(sde_latex)
```

**Example Output:**

$$\frac{dZ}{dt} = 0.4523 \cdot Z \left(1 - \frac{Z}{98.72}\right)$$

### Tables

```r
# Coefficient table
coef_table <- coefficient_table(equation, format = "latex")

# Model comparison
models <- list(
  "Linear" = fit_specified_equation("a + b*Z", data, "dZ"),
  "Quadratic" = fit_specified_equation("a + b*Z + c*Z^2", data, "dZ"),
  "Logistic" = fit_specified_equation("r*Z*(1-Z/K)", data, "dZ")
)
comparison <- model_comparison_table(models, data, "dZ", format = "markdown")
```

### Report Generation

```r
# Collect results
results <- list(
  data = data,
  exploration = exploration,
  equation = equation,
  sde = sde,
  validation = validation
)

# Generate markdown report
generate_report(
  results,
  output_file = file.path(tempdir(), "analysis_report"),
  format = "markdown",
  title = "Dynamics Analysis Report"
)

# Export to multiple formats
export_results(results, output_dir = tempdir(), 
               formats = c("rds", "csv", "json"))
```

---

## 11. Recovery Test Suite

### 11.1 ODE Recovery: Lorenz System

The Lorenz system (1963) represents a canonical test for chaotic ODE recovery:

$$\frac{dx}{dt} = \sigma(y - x)$$

$$\frac{dy}{dt} = x(\rho - z) - y$$

$$\frac{dz}{dt} = xy - \beta z$$

**Classical Parameters:** $\sigma = 10$, $\rho = 28$, $\beta = 8/3$

This system exhibits the famous "butterfly" strange attractor with sensitive dependence on initial conditions.

#### Implementation

```r
library(EmpiricalDynamics)
library(JuliaCall)

set.seed(42)

CONFIG <- list(
  sigma = 10, rho = 28, beta = 8/3,
  n_obs = 5000, dt = 0.005,
  x0 = 1, y0 = 1, z0 = 1,
  tvr_solver = "clarabel",   # Interior point solver (v0.1.3+)
  tvr_lambda = "auto",
  complexity = 20,
  iterations = 1000,
  parsimony = 0.0001
)
```

#### Lorenz System Function

```r
lorenz <- function(state, sigma, rho, beta) {
  x <- state[1]; y <- state[2]; z <- state[3]
  c(
    sigma * (y - x),
    x * (rho - z) - y,
    x * y - beta * z
  )
}
```

#### Runge-Kutta 4th Order Integrator

```r
rk4_step <- function(state, dt, sigma, rho, beta) {
  k1 <- lorenz(state, sigma, rho, beta)
  k2 <- lorenz(state + dt/2 * k1, sigma, rho, beta)
  k3 <- lorenz(state + dt/2 * k2, sigma, rho, beta)
  k4 <- lorenz(state + dt * k3, sigma, rho, beta)
  state + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
}
```

#### TVR Derivative Computation

```r
# With CLARABEL (v0.1.3+): zero warnings, clean convergence
dX_tvr <- compute_derivative(Z = X, t = time, method = "tvr",
                              lambda = "auto", solver = "clarabel")
# Lambda CV: 30/30 optimal, 0/30 inaccurate, 0/30 failed

dY_tvr <- compute_derivative(Z = Y, t = time, method = "tvr",
                              lambda = "auto", solver = "clarabel")

dZ_tvr <- compute_derivative(Z = Z, t = time, method = "tvr",
                              lambda = "auto", solver = "clarabel")
```

#### Observed Results (v0.1.3, CLARABEL + Rescaling)

| Equation | True Form | $R^2$ vs Truth | Solver Status |
|----------|-----------|----------------|---------------|
| $dx/dt$ | $10(y - x)$ | 0.937 | 30/30 optimal |
| $dy/dt$ | $28x - xz - y$ | 0.960 | 30/30 optimal |
| $dz/dt$ | $xy - 2.667z$ | 0.914 | 30/30 optimal |
| **Average** | | **0.937** | |

> **Note:** The $R^2$ values reflect the combined effect of TVR derivative estimation and symbolic regression (SymbolicRegression.jl, a stochastic genetic algorithm). The symbolic search introduces run-to-run variability. TVR itself recovers derivatives with near-perfect fidelity for this clean deterministic system.

---

### 11.2 SDE Recovery: GLS Iterative with Quadratic Variation Diffusion

This test validates recovery of both drift and diffusion functions from stochastic data.

**Target SDE:**

$$dZ_t = \underbrace{\left[10\sin(X_t) - 2.5\,Z_t^3\right]}_{\text{Drift } f(X,Z)}\,dt + \underbrace{\left[0.10 + 0.06\,|X_t|\right]}_{\text{Diffusion } g(X)}\,dW_t$$

**Parameters:**
- Drift: $a_f = 10$, $b_f = 2.5$ (scaled by `drift_scale = 5.0`)
- Diffusion: $a_g = 0.1$, $b_g = 0.06$ (scaled by `diff_scale = 0.2`)

#### Configuration

```r
CONFIG <- list(
  n_obs = 5000,
  dt = 0.005,
  drift_scale = 5.0,
  diff_scale = 0.2,
  tvr_solver = "clarabel",   # v0.1.3+
  tvr_lambda = "auto",
  gls_max_iter = 8,
  gls_tol = 0.001,
  drift_complexity = 20,
  drift_iterations = 600,
  drift_parsimony = 0.0002
)
```

#### Diffusion Estimation via Quadratic Variation (v0.1.3+)

```r
# After GLS iterative drift refinement, estimate diffusion
# directly from increments (bypasses the TVR-diffusion tension)
diff_model <- estimate_diffusion_qv(
  Z = Z,
  t = time,
  predictors = c("X", "absX"),
  data = data_full,
  method = "linear"
)

diff_final <- predict(diff_model, newdata = data_full)
```

#### Observed Results (v0.1.3, CLARABEL + Quadratic Variation)

| Component | True Form | $R^2$ vs Truth | RMSE | Method |
|-----------|-----------|----------------|------|--------|
| **Drift** | $10\sin(X) - 2.5Z^3$ | 0.841 | 0.547 | TVR + GLS iterative |
| **Diffusion** | $0.10 + 0.06 \vert X \vert$ | **0.985** | 0.063 | Quadratic variation |

#### Historical Comparison: Diffusion Estimation Methods

| Version | Solver | Diffusion Method | Drift $R^2$ | Diffusion $R^2$ |
|---------|--------|------------------|-------------|-----------------|
| Pre-CVXR 1.8 | OSQP (fallback to savgol) | Residual-based | 0.864 | 0.591 |
| v0.1.3 | OSQP + rescaling | Residual-based | 0.887 | 0.070 |
| v0.1.3 | CLARABEL + rescaling | Residual-based | 0.841 | 0.005 |
| **v0.1.3** | **CLARABEL + rescaling** | **Quadratic variation** | **0.841** | **0.985** |

> **Key insight:** The table above demonstrates the fundamental tension between TVR and residual-based diffusion estimation. As the TVR solver improves (OSQP → CLARABEL), the drift benefits but the residual-based diffusion collapses (0.591 → 0.005) because TVR removes the high-frequency signal that carries the diffusion signature. Quadratic variation resolves this completely by estimating diffusion from raw increments, achieving $R^2 = 0.985$ regardless of TVR quality.

#### Signal-to-Noise Ratio

| Metric | Value | Interpretation |
|--------|-------|----------------|
| SNR | 0.29 | Challenging recovery conditions (noise dominates signal) |
| GLS Iterations | 8 | Maximum iterations reached |
| GLS Converged | Variable | Depends on stochastic search |

---

## 12. Best Practices

### Differentiation

| Practice | Rationale |
|----------|-----------|
| Start with TVR using CLARABEL | Most robust solver for convex optimization |
| Use `suggest_differentiation_method()` | Data-driven method selection |
| Always plot diagnostics | Verify derivative quality visually |
| Check sampling frequency | Use `diagnose_sampling_frequency()` |
| For SDE: estimate diffusion via QV | TVR residuals lose diffusion signal |

### Equation Discovery

| Practice | Rationale |
|----------|-----------|
| Use theory when available | `fit_specified_equation()` is more reliable |
| Prefer parsimony | Simpler equations generalize better |
| Run multiple searches | Compare results for robustness |
| Validate thoroughly | Do not trust single-run results |

### SDE Estimation

| Practice | Rationale |
|----------|-----------|
| Use `estimate_diffusion_qv()` for diffusion | Robust to TVR smoothing |
| Use residual-based weights in GLS loop | Only relative scale matters for weighting |
| Declare convergence only when the objective **and** the iterate have both settled | Either alone stops on a run that is still moving: measured, the objective moved 0.065% while the fitted function moved 9.2% |
| Compare candidates of a trajectory under **one** set of weights | The GLS weights change every iteration, so deviances computed under their own weights are not comparable |
| Refit the constants when cross-validating a discovered equation | Its constants are literals, so a split that does not re-estimate them leaves the model unchanged and measures nothing new |
| Never define a name twice in `R/` | Collation decides which one wins, silently, and the dead copy is the one people read and edit |
| Check SNR before interpreting results | Low SNR limits recovery |
| Compare with `diffusion_method = "residual"` | Sanity check |

### Validation

| Practice | Rationale |
|----------|-----------|
| Use block CV for time series | Preserves temporal dependence |
| Check residual diagnostics | Before trusting results |
| Verify qualitative behavior | Match domain knowledge |
| Use bootstrap for uncertainty | Confidence intervals on parameters |

### Reporting

| Practice | Rationale |
|----------|-----------|
| Report uncertainty | Standard errors or confidence intervals |
| Include model comparison | Show alternatives considered |
| Highlight validation metrics | Transparency on model quality |
| Discuss limitations | Assumptions and caveats |

---

## 13. References

### Core Methodology

1. Brunton, S. L., & Kutz, J. N. (2019). *Data-Driven Science and Engineering: Machine Learning, Dynamical Systems, and Control*. Cambridge University Press.

2. Schmidt, M., & Lipson, H. (2009). Distilling free-form natural laws from experimental data. *Science*, 324(5923), 81–85.

3. Chartrand, R. (2011). Numerical differentiation of noisy, nonsmooth data. *ISRN Applied Mathematics*, 2011, Article ID 164564.

### Stochastic Differential Equations

4. Øksendal, B. (2003). *Stochastic Differential Equations: An Introduction with Applications* (6th ed.). Springer.

5. Kloeden, P. E., & Platen, E. (1992). *Numerical Solution of Stochastic Differential Equations*. Springer.

### Symbolic Regression

6. Cranmer, M. (2023). Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl. *arXiv preprint arXiv:2305.01582*.

### Chaotic Systems

7. Lorenz, E. N. (1963). Deterministic nonperiodic flow. *Journal of the Atmospheric Sciences*, 20(2), 130–141.

---

*Documentation for EmpiricalDynamics v0.1.14. Licensed GPL (>= 3). For issues and contributions, visit the [GitHub repository](https://github.com/IsadoreNabi/EmpiricalDynamics).*
