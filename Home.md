# EmpiricalDynamics: Comprehensive Documentation

[![R Package](https://img.shields.io/badge/R-Package-blue.svg)](https://www.r-project.org/)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg)]()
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
    - 11.2 [SDE Recovery: GLS Iterative with Symbolic Diffusion](#112-sde-recovery-gls-iterative-with-symbolic-diffusion)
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

### From Local Source

```r
install.packages("EmpiricalDynamics", repos = NULL, type = "source")
```

### Using devtools

```r
devtools::install_github("your-repo/EmpiricalDynamics")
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

Let $\mathcal{M}^*$ denote the true data-generating mechanism with functional form $f^*(\mathbf{x}; \boldsymbol{\theta}^*)$. The recovery test procedure consists of:

1. **Generation Phase**: Simulate observations $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ from:
$$
y_i = f^*(\mathbf{x}_i; \boldsymbol{\theta}^*) + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{D}(\sigma)
$$

2. **Recovery Phase**: Apply the discovery algorithm $\mathcal{A}$ to obtain $\hat{f}(\mathbf{x}; \hat{\boldsymbol{\theta}})$

3. **Evaluation Phase**: Assess structural and parametric recovery via metrics:
$$
R^2_{\text{structural}} = 1 - \frac{\sum_i \left(f^*(\mathbf{x}_i; \boldsymbol{\theta}^*) - \hat{f}(\mathbf{x}_i; \hat{\boldsymbol{\theta}})\right)^2}{\sum_i \left(f^*(\mathbf{x}_i; \boldsymbol{\theta}^*) - \bar{f}^*\right)^2}
$$

#### Epistemological Implications

This procedure resolves uncertainty regarding the **structural identification capacity** of the methodology by verifying whether the system can rediscover and faithfully reconstruct the underlying functional logic solely from observational evidence. This provides evidence—though not absolute guarantee—that detected patterns are not statistical artifacts or noise memorization.

**Critical Caveats:**

| Aspect | Implication |
|--------|-------------|
| **Necessary Condition** | Recovery tests establish structural recovery as a necessary but not sufficient condition for genuine causal inference |
| **Irreducible Uncertainties** | Spurious correlations, unobserved confounders, and unanticipated assumption violations remain possible |
| **Sensitivity Analysis** | Permits evaluation of method sensitivity to sample size $n$, noise level $\sigma$, and model complexity |
| **Simulation-to-Reality Gap** | The transition from simulated to real data necessarily preserves an irreducible gap—since it is impossible to anticipate all ways reality may differ from imagination—although the degree of this insufficiency can be substantially reduced through rigorous experimental design |

**Design Principle:** The more diverse, noisy, and "agnostic" with respect to assumptions the synthetic data employed, the greater the accumulated evidence toward realistic conditions.

### 3.2 Ordinary Differential Equations (ODEs)

An ordinary differential equation describes the evolution of a state variable $Z(t)$ according to:

$$
\frac{dZ}{dt} = f(Z, \mathbf{X}; \boldsymbol{\theta})
$$

where:
- $Z(t)$ is the endogenous state variable
- $\mathbf{X}(t)$ represents exogenous forcing variables
- $\boldsymbol{\theta}$ is the parameter vector
- $f(\cdot)$ is the drift function to be discovered

**Example: Logistic Growth**

$$
\frac{dZ}{dt} = rZ\left(1 - \frac{Z}{K}\right)
$$

with growth rate $r$ and carrying capacity $K$.

### 3.3 Stochastic Differential Equations (SDEs)

When systems exhibit intrinsic randomness, the appropriate model is an Itô stochastic differential equation:

$$
dZ_t = f(Z_t, \mathbf{X}_t; \boldsymbol{\theta})\,dt + g(Z_t, \mathbf{X}_t; \boldsymbol{\phi})\,dW_t
$$

where:
- $f(\cdot)$ is the **drift function** (deterministic component)
- $g(\cdot)$ is the **diffusion function** (stochastic intensity)
- $W_t$ is a standard Wiener process (Brownian motion)
- $dW_t \sim \mathcal{N}(0, dt)$

**Discrete Approximation (Euler-Maruyama):**

$$
Z_{t+\Delta t} = Z_t + f(Z_t, \mathbf{X}_t)\Delta t + g(Z_t, \mathbf{X}_t)\sqrt{\Delta t}\,\xi_t, \quad \xi_t \sim \mathcal{N}(0,1)
$$

---

## 4. Workflow Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    EmpiricalDynamics Workflow                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐     │
│  │ Raw Data │───▶│ Compute  │───▶│ Explore  │───▶│ Symbolic │     │
│  │ Z(t)     │    │ dZ/dt    │    │ Dynamics │    │ Search   │     │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘     │
│       │               │               │               │            │
│       │               ▼               │               ▼            │
│       │          TVR/Spline          │          f̂(Z,X)           │
│       │          Savgol/FD           │                            │
│       │                              │               │            │
│       │         ┌────────────────────┘               │            │
│       │         │                                    │            │
│       │         ▼                                    ▼            │
│       │    ┌──────────┐                       ┌──────────┐        │
│       │    │ Residual │──────────────────────▶│ Estimate │        │
│       │    │ Analysis │                       │ Diffusion│        │
│       │    └──────────┘                       └──────────┘        │
│       │         │                                    │            │
│       │         │         ┌──────────────────────────┘            │
│       │         │         │                                       │
│       │         ▼         ▼                                       │
│       │    ┌─────────────────┐    ┌──────────┐    ┌──────────┐   │
│       └───▶│    Validate     │───▶│ Simulate │───▶│  Report  │   │
│            │ Cross-Validation│    │Trajectory│    │  Output  │   │
│            └─────────────────┘    └──────────┘    └──────────┘   │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
```

---

## 5. Numerical Differentiation

Computing reliable derivatives from noisy data is the critical first step. The package offers several methods optimized for different data characteristics.

### 5.1 Total Variation Regularization (TVR)

**Recommended for most applications**, especially economic data with trends and structural breaks.

TVR solves the optimization problem:

$$
\hat{\dot{Z}} = \underset{\dot{Z}}{\arg\min} \left\| Z - \int_0^t \dot{Z}(\tau)\,d\tau \right\|_2^2 + \lambda \|\Delta \dot{Z}\|_1
$$

where:
- The first term ensures reconstruction fidelity
- The second term (total variation penalty) promotes piecewise smoothness
- $\lambda$ controls the regularization strength

```r
deriv_tvr <- compute_derivative(
  y = data$Z,
  time = data$time,
  method = "tvr",
  lambda = "auto",  # Automatic regularization selection
  solver = "osqp"   # Recommended solver
)

# Plot diagnostic
plot_tvr_diagnostic(deriv_tvr)
```

**Automatic Lambda Selection:**

The package implements several criteria for automatic $\lambda$ selection:
- **GCV (Generalized Cross-Validation)**
- **L-curve method**
- **Discrepancy principle** (when noise level is known)

### 5.2 Alternative Methods

| Method | Use Case | Parameters |
|--------|----------|------------|
| **Savitzky-Golay** | Smooth data, preserve peaks | `window`, `order` |
| **Smoothing Spline** | High noise, smooth underlying signal | `spar` |
| **Finite Differences** | Clean data, fast computation | — |
| **Spectral** | Periodic data only (Gibbs phenomenon warning) | — |

```r
# Savitzky-Golay filter
deriv_sg <- compute_derivative(y, time, method = "savgol", 
                                window = 11, order = 3)

# Smoothing spline
deriv_spline <- compute_derivative(y, time, method = "spline", 
                                    spar = 0.7)

# Finite differences
deriv_fd <- compute_derivative(y, time, method = "fd")

# Spectral (periodic data ONLY)
deriv_spec <- compute_derivative(y, time, method = "spectral")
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
  method = "levenberg-marquardt",  # Robust optimization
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

Model the conditional variance (diffusion function):

```r
# Model conditional variance
var_model <- model_conditional_variance(
  residuals = resid,
  data = data,
  predictors = c("Z"),
  method = "linear",  # or "quadratic", "symbolic"
  transform = "absolute"
)

# Construct complete SDE
sde <- construct_sde(
  drift = equation,
  diffusion = var_model,
  variable = "Z"
)

print(sde)
```

**Diffusion Estimation Methods:**

| Method | Model Form | Use Case |
|--------|------------|----------|
| `linear` | $g(Z) = \sigma_0 + \sigma_1|Z|$ | Simple state-dependent volatility |
| `quadratic` | $g(Z) = \sigma_0 + \sigma_1|Z| + \sigma_2 Z^2$ | More flexible |
| `symbolic` | Discovered via symbolic regression | Maximum flexibility |

### 8.3 Iterative GLS Estimation

When heteroscedasticity is significant, iterative Generalized Least Squares (GLS) provides unbiased drift estimates:

**Algorithm:**

$$
\begin{aligned}
&\textbf{Input: } \text{Data } \{(Z_i, \mathbf{X}_i, \dot{Z}_i)\}_{i=1}^n, \text{ tolerance } \epsilon \\
&\textbf{Initialize: } \hat{f}^{(0)} \leftarrow \text{OLS estimate} \\
&\textbf{for } k = 1, 2, \ldots \textbf{ do:} \\
&\quad 1. \ r_i^{(k)} \leftarrow \dot{Z}_i - \hat{f}^{(k-1)}(Z_i, \mathbf{X}_i) \\
&\quad 2. \ \hat{g}^{(k)}(\cdot) \leftarrow \text{EstimateDiffusion}(|r^{(k)}|, Z, \mathbf{X}) \\
&\quad 3. \ w_i^{(k)} \leftarrow 1/\hat{g}^{(k)}(Z_i, \mathbf{X}_i)^2 \\
&\quad 4. \ \hat{f}^{(k)} \leftarrow \text{WeightedSymbolicSearch}(\dot{Z}, Z, \mathbf{X}; w^{(k)}) \\
&\quad 5. \ \textbf{if } \|\hat{f}^{(k)} - \hat{f}^{(k-1)}\| < \epsilon \textbf{ then break} \\
&\textbf{end for} \\
&\textbf{Output: } \hat{f}^{(k)}, \hat{g}^{(k)}
\end{aligned}
$$

```r
# Iterative GLS estimation
sde <- estimate_sde_iterative(
  drift_formula = "a + b * Z + c * Z^2",
  data = data,
  derivative_col = "dZ",
  diffusion_formula = "sigma * (1 + tau * abs(Z))",
  max_iter = 20,
  tolerance = 1e-4
)

# Check convergence
print(sde$converged)
print(sde$iterations)
```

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

$$
\frac{dZ}{dt} = 0.4523 \cdot Z \left(1 - \frac{Z}{98.72}\right)
$$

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

$$
\begin{aligned}
\frac{dx}{dt} &= \sigma(y - x) \\
\frac{dy}{dt} &= x(\rho - z) - y \\
\frac{dz}{dt} &= xy - \beta z
\end{aligned}
$$

**Classical Parameters:** $\sigma = 10$, $\rho = 28$, $\beta = 8/3$

This system exhibits the famous "butterfly" strange attractor with sensitive dependence on initial conditions.

#### Implementation

```r
# ==============================================================================
# HELL TEST - CHAOS: LORENZ SYSTEM
# Deterministic Chaotic ODE Recovery (no stochastic noise)
# ==============================================================================

library(EmpiricalDynamics)
library(JuliaCall)

set.seed(42)

# Configuration
CONFIG <- list(
  # Lorenz parameters (classical)
  sigma = 10,
  rho = 28,
  beta = 8/3,
  
  # Simulation
  n_obs = 5000,
  dt = 0.005,          # Small step for precise RK4
  x0 = 1, y0 = 1, z0 = 1,
  
  # TVR
  tvr_solver = "osqp",
  tvr_lambda = "auto",
  
  # Symbolic search (aggressive for complex equations)
  complexity = 20,
  iterations = 1000,
  parsimony = 0.0001   # Very low for exploration
)
```

#### Lorenz System Function

```r
lorenz <- function(state, sigma, rho, beta) {
  x <- state[1]
  y <- state[2]
  z <- state[3]
  
  c(
    sigma * (y - x),           # dx/dt
    x * (rho - z) - y,         # dy/dt
    x * y - beta * z           # dz/dt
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

#### Full Simulation and Recovery Pipeline

```r
# Simulate
n <- CONFIG$n_obs
dt <- CONFIG$dt
time <- seq(0, by = dt, length.out = n)

X <- Y_ <- Z <- numeric(n)
X[1] <- CONFIG$x0; Y_[1] <- CONFIG$y0; Z[1] <- CONFIG$z0

true_dX <- true_dY <- true_dZ <- numeric(n)

for (i in 1:(n - 1)) {
  state <- c(X[i], Y_[i], Z[i])
  derivs <- lorenz(state, CONFIG$sigma, CONFIG$rho, CONFIG$beta)
  
  true_dX[i] <- derivs[1]
  true_dY[i] <- derivs[2]
  true_dZ[i] <- derivs[3]
  
  new_state <- rk4_step(state, dt, CONFIG$sigma, CONFIG$rho, CONFIG$beta)
  X[i + 1] <- new_state[1]
  Y_[i + 1] <- new_state[2]
  Z[i + 1] <- new_state[3]
}

# Compute derivatives with TVR
dX_tvr <- compute_derivative(Z = X, t = time, method = "tvr", 
                              lambda = "auto", solver = "osqp")
dY_tvr <- compute_derivative(Z = Y_, t = time, method = "tvr", 
                              lambda = "auto", solver = "osqp")
dZ_tvr <- compute_derivative(Z = Z, t = time, method = "tvr", 
                              lambda = "auto", solver = "osqp")

# Prepare dataset with transformations
data_lorenz <- data.frame(
  time = time, X = X, Y = Y_, Z = Z,
  dX = dX_tvr$derivative, dY = dY_tvr$derivative, dZ = dZ_tvr$derivative,
  XY = X * Y_, XZ = X * Z, YZ = Y_ * Z,
  X2 = X^2, Y2 = Y_^2, Z2 = Z^2,
  YmX = Y_ - X  # σ(Y-X) should emerge
)

# Symbolic search for each equation
# dx/dt = σ(y - x) = 10(Y - X)
results_dX <- julia_call("run_symbolic_search_robust",
  "data.csv", "dX", c("X", "Y", "Z", "YmX"),
  as.integer(CONFIG$complexity), as.integer(CONFIG$iterations),
  CONFIG$parsimony, "")

# dy/dt = x(ρ - z) - y = 28X - XZ - Y
results_dY <- julia_call("run_symbolic_search_robust",
  "data.csv", "dY", c("X", "Y", "Z", "XZ"),
  as.integer(CONFIG$complexity), as.integer(CONFIG$iterations),
  CONFIG$parsimony, "")

# dz/dt = xy - βz = XY - 2.667Z
results_dZ <- julia_call("run_symbolic_search_robust",
  "data.csv", "dZ", c("X", "Y", "Z", "XY"),
  as.integer(CONFIG$complexity), as.integer(CONFIG$iterations),
  CONFIG$parsimony, "")
```

#### Validation Metrics

```r
# R² against analytical truth
metrics <- list(
  dX_r2 = cor(true_dX, pred_dX, use = "complete.obs")^2,
  dY_r2 = cor(true_dY, pred_dY, use = "complete.obs")^2,
  dZ_r2 = cor(true_dZ, pred_dZ, use = "complete.obs")^2
)

avg_r2 <- mean(c(metrics$dX_r2, metrics$dY_r2, metrics$dZ_r2))

# Performance classification
if (avg_r2 > 0.95) {
  message("EXCELLENT: Chaotic system recovered with high precision")
} else if (avg_r2 > 0.80) {
  message("GOOD: Main structure captured")
} else if (avg_r2 > 0.50) {
  message("PARTIAL: Some equations recovered")
} else {
  message("INSUFFICIENT: Increase iterations or complexity")
}
```

#### Expected Results

| Equation | True Form | Expected Recovery | Target $R^2$ |
|----------|-----------|-------------------|--------------|
| $dx/dt$ | $10(y - x)$ | $\approx 10 \cdot \text{YmX}$ | $> 0.99$ |
| $dy/dt$ | $28x - xz - y$ | $\approx 28X - XZ - Y$ | $> 0.99$ |
| $dz/dt$ | $xy - 2.667z$ | $\approx XY - 2.667Z$ | $> 0.99$ |

---

### 11.2 SDE Recovery: GLS Iterative with Symbolic Diffusion

This test validates recovery of both drift and diffusion functions from stochastic data.

**Target SDE:**

$$
dZ_t = \underbrace{\left[a_f \sin(X_t) - b_f Z_t^3\right]}_{\text{Drift } f(X,Z)}\,dt + \underbrace{\left[a_g + b_g|X_t|\right]}_{\text{Diffusion } g(X)}\,dW_t
$$

**Default Parameters:** 
- Drift: $a_f = 10$, $b_f = 2.5$ (scaled by `drift_scale = 5.0`)
- Diffusion: $a_g = 0.1$, $b_g = 0.06$ (scaled by `diff_scale = 0.2`)

#### Configuration

```r
CONFIG <- list(
  # Simulation - Higher SNR for feasible recovery
  n_obs = 5000,
  dt = 0.005,              # Smaller dt = more precise Euler-Maruyama
  drift_scale = 5.0,       # Stronger drift
  diff_scale = 0.2,        # Weaker diffusion
  
  # TVR
  tvr_solver = "osqp",
  tvr_lambda = "auto",
  
  # Iterative GLS
  gls_max_iter = 8,
  gls_tol = 0.001,
  
  # Symbolic search - Drift
  drift_complexity = 20,
  drift_iterations = 600,
  drift_parsimony = 0.0002,
  
  # Symbolic search - Diffusion
  diff_complexity = 12,
  diff_iterations = 400,
  diff_parsimony = 0.0005
)

# Scaled parameters
a_drift <- 2 * CONFIG$drift_scale      # = 10.0
b_drift <- 0.5 * CONFIG$drift_scale    # = 2.5
a_diff <- 0.5 * CONFIG$diff_scale      # = 0.1
b_diff <- 0.3 * CONFIG$diff_scale      # = 0.06
```

#### Euler-Maruyama Simulation

```r
n <- CONFIG$n_obs
dt <- CONFIG$dt
time <- seq(0, by = dt, length.out = n)
X <- 3 * sin(time * 0.5)  # Exogenous forcing

Z <- numeric(n)
Z[1] <- 0
true_drift <- true_diff <- numeric(n)

for (i in 1:(n - 1)) {
  f_t <- a_drift * sin(X[i]) - b_drift * Z[i]^3
  g_t <- a_diff + b_diff * abs(X[i])
  
  true_drift[i] <- f_t
  true_diff[i] <- g_t
  
  dW <- rnorm(1, mean = 0, sd = sqrt(dt))
  Z[i + 1] <- Z[i] + f_t * dt + g_t * dW
}

# Signal-to-Noise Ratio
signal_mag <- mean(abs(true_drift)) * dt
noise_mag <- mean(true_diff) * sqrt(dt)
snr <- signal_mag / noise_mag
```

#### Iterative GLS Algorithm

```r
# Expression evaluation helper
eval_expression <- function(expr, data) {
  env <- new.env(parent = baseenv())
  env$sin <- base::sin; env$cos <- base::cos; env$abs <- base::abs
  env$exp <- base::exp; env$log <- base::log; env$sqrt <- base::sqrt
  for (nm in names(data)) env[[nm]] <- data[[nm]]
  
  tryCatch({
    result <- eval(parse(text = expr), envir = env)
    if (length(result) == 1) rep(result, nrow(data)) else result
  }, error = function(e) rep(NA, nrow(data)))
}

# Initial drift search
drift_results <- julia_call(
  "run_symbolic_search_robust",
  "data.csv", "dZ", c("X", "Z", "sinX", "Z3", "absX"),
  as.integer(CONFIG$drift_complexity),
  as.integer(CONFIG$drift_iterations),
  CONFIG$drift_parsimony, ""
)

current_drift_expr <- (drift_results %>% arrange(loss) %>% slice(1))$expression
drift_pred <- eval_expression(current_drift_expr, data_full)
residuals_current <- data_full$dZ - drift_pred

prev_rmse <- sqrt(mean(residuals_current^2, na.rm = TRUE))
converged <- FALSE
best_drift_expr_gls <- current_drift_expr

for (iter in 1:CONFIG$gls_max_iter) {
  
  # Step 5a: Estimate diffusion from current residuals
  diff_model <- model_conditional_variance(
    residuals = residuals_current,
    predictors = c("X", "absX"),
    data = data_full,
    method = "linear",
    transform = "absolute"
  )
  
  sigma_pred <- predict(diff_model, newdata = data_full)
  sigma_pred[sigma_pred < 0.01] <- 0.01  # Floor
  
  # Step 5b: Compute GLS weights
  weights <- 1 / (sigma_pred^2)
  weights <- weights / mean(weights)  # Normalize
  
  # Step 5c: Re-estimate drift with weights
  data_weighted <- data_full
  data_weighted$dZ_weighted <- data_full$dZ * sqrt(weights)
  
  drift_results_iter <- julia_call(
    "run_symbolic_search_robust",
    "data_weighted.csv", "dZ", pred_drift,
    as.integer(CONFIG$drift_complexity),
    as.integer(max(200, CONFIG$drift_iterations / 2)),
    CONFIG$drift_parsimony * 2, ""
  )
  
  new_drift_expr <- (drift_results_iter %>% arrange(loss) %>% slice(1))$expression
  
  # Step 5d: Update residuals
  drift_pred <- eval_expression(new_drift_expr, data_full)
  residuals_current <- data_full$dZ - drift_pred
  
  current_rmse <- sqrt(mean(residuals_current^2, na.rm = TRUE))
  improvement <- (prev_rmse - current_rmse) / prev_rmse * 100
  
  # Store best
  if (current_rmse < prev_rmse || iter == 1) {
    best_drift_expr_gls <- new_drift_expr
    best_diff_model <- diff_model
  }
  
  # Check convergence
  if (abs(improvement) < CONFIG$gls_tol * 100) {
    converged <- TRUE
    break
  }
  
  prev_rmse <- current_rmse
  current_drift_expr <- new_drift_expr
}
```

#### Symbolic Diffusion Search

```r
# Target for diffusion: |residuals| / sqrt(dt) with smoothing
resid_magnitude <- abs(residuals_final) / sqrt(dt)

# Median smoothing for robustness
smooth_resid <- function(x, k = 21) {
  n <- length(x)
  result <- numeric(n)
  half_k <- floor(k / 2)
  for (i in 1:n) {
    start <- max(1, i - half_k)
    end <- min(n, i + half_k)
    result[i] <- median(x[start:end])
  }
  result
}

resid_smoothed <- smooth_resid(resid_magnitude, k = 21)

# Symbolic search for diffusion
diff_results <- julia_call(
  "run_symbolic_search_robust",
  "data_diff.csv", "sigma",
  c("X", "absX"),
  as.integer(CONFIG$diff_complexity),
  as.integer(CONFIG$diff_iterations),
  CONFIG$diff_parsimony, ""
)
```

#### Validation Metrics

```r
metrics <- list(
  # Drift metrics
  drift_r2_tvr = cor(data_full$dZ, drift_final, use = "complete.obs")^2,
  drift_r2_true = cor(data_full$true_drift, drift_final, use = "complete.obs")^2,
  drift_rmse = sqrt(mean((data_full$true_drift - drift_final)^2, na.rm = TRUE)),
  
  # Diffusion metrics
  diff_r2_true = cor(data_full$true_diff, diff_final, use = "complete.obs")^2,
  diff_rmse = sqrt(mean((data_full$true_diff - diff_final)^2, na.rm = TRUE))
)

# Performance evaluation
drift_ok <- metrics$drift_r2_true > 0.75
diff_ok <- metrics$diff_r2_true > 0.30

if (drift_ok && diff_ok) {
  message("SUCCESS: Both components recovered")
} else if (drift_ok) {
  message("PARTIAL: Drift OK, diffusion insufficient")
} else if (diff_ok) {
  message("PARTIAL: Diffusion OK, drift insufficient")
} else {
  message("INSUFFICIENT: Both components need improvement")
}
```

#### Expected Results

| Component | True Form | Target $R^2$ | Notes |
|-----------|-----------|--------------|-------|
| **Drift** | $10\sin(X) - 2.5Z^3$ | $> 0.75$ | Easier to recover |
| **Diffusion** | $0.1 + 0.06|X|$ | $> 0.30$ | Harder due to noise |

**Diagnostic Summary:**

| Metric | Interpretation |
|--------|----------------|
| SNR $> 1$ | Signal dominates noise (recoverable) |
| SNR $< 0.5$ | Challenging recovery conditions |
| GLS Converged | Iterative refinement successful |
| Iterations $< 5$ | Fast convergence |

---

## 12. Best Practices

### Differentiation

| Practice | Rationale |
|----------|-----------|
| Start with TVR | Most robust for economic/social science data |
| Use `suggest_differentiation_method()` | Data-driven method selection |
| Always plot diagnostics | Verify derivative quality visually |
| Check sampling frequency | Use `diagnose_sampling_frequency()` |

### Equation Discovery

| Practice | Rationale |
|----------|-----------|
| Use theory when available | `fit_specified_equation()` is more reliable |
| Prefer parsimony | Simpler equations generalize better |
| Run multiple searches | Compare results for robustness |
| Validate thoroughly | Don't trust single-run results |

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

## Session Information

```r
sessionInfo()
```

---

*Documentation generated for EmpiricalDynamics package. For issues and contributions, please visit the [GitHub repository](https://github.com/your-repo/EmpiricalDynamics).*
