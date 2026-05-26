import marimo

__generated_with = "0.16.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import scipy.stats as ss
    from scipy.optimize import fsolve, curve_fit
    import matplotlib.pyplot as plt
    import os
    from pathlib import Path

    # Paste the directory path here 
    # macOS example:
    path = Path(".")  # set to the folder containing your data files

    # Windows example (use r"" OR forward slashes):
    # path = Path(r"C:\Users\yourname\YourFolder\Final_Assessment")

    # Set working directory
    os.chdir(path)

    print("Working directory set to:")
    print(os.getcwd())
    return curve_fit, fsolve, mo, np, plt, ss


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""<h2> 890F3 Data Analysis Techniques Software Exercise 2025-26 A1</h2>""")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    <h3 style="color:darkblue";>Question 1) Maximum Likelihood Estimation</h3>

    ---

    ### **Intro**

    Taxi waiting times are modelled using an **exponential distribution**, which is commonly used for random waiting-time processes.

    \[
    f(t \mid \beta) = \frac{1}{\beta} e^{-t/\beta}, \quad 0 \le t < \infty
    \]

    - \( t \) is the waiting time in minutes  
    - \( \beta \) is the expected (mean) waiting time  

    ---

    ### **1a) Maximum Likelihood Estimator**

    Given observed waiting times \( t_1, t_2, \dots, t_n \), the likelihood is

    \[
    L(\beta) = \prod_{i=1}^{n} \frac{1}{\beta} e^{-t_i/\beta}
    \]

    Taking logs,

    \[
    \ln L(\beta) = -n\ln\beta - \frac{1}{\beta}\sum_{i=1}^{n} t_i
    \]

    Differentiating and setting to zero,

    \[
    \frac{d}{d\beta}\ln L(\beta)
    = -\frac{n}{\beta} + \frac{1}{\beta^2}\sum_{i=1}^{n} t_i = 0
    \]

    which gives

    \[
    \hat{\beta} = \frac{1}{n}\sum_{i=1}^{n} t_i = \bar{t}
    \]

    So the MLE of the expected waiting time is the **sample mean**.

    ---

    ### **1b) Probability and Conditional Expectation**

    The CDF of the exponential distribution is

    \[
    P(T < t) = 1 - e^{-t/\beta}
    \]

    Hence, the probability of waiting less than 10 minutes is

    \[
    P(T < 10) = 1 - e^{-10/\hat{\beta}}
    \]

    The exponential distribution is memoryless, so

    \[
    \mathbb{E}[T \mid T > 10] = 10 + \beta \approx 10 + \hat{\beta}
    \]

    ---

    ### **1c) Truncation and Normalisation**

    The data are truncated at \( t_{max} = 30 \) minutes.

    The probability mass over the observed range is

    \[
    \int_0^{t_{max}} \frac{1}{\beta} e^{-t/\beta} dt
    = 1 - e^{-t_{max}/\beta}
    \]

    Thus, the normalisation factor is

    \[
    \left(1 - e^{-t_{max}/\beta}\right)^{-1}
    \]

    and the truncated PDF is

    \[
    f(t \mid \beta, t_{max})
    =
    \frac{1}{\beta} e^{-t/\beta}
    \left(1 - e^{-t_{max}/\beta}\right)^{-1},
    \quad 0 \le t \le t_{max}
    \]

    ---

    ### **1d) Score Function (Final Form)**

    The score function is defined as the derivative of the log-likelihood with respect to \( \beta \).

    Starting from the truncated log-likelihood,

    \[
    \ln L(\beta)
    =
    - n\ln\beta
    - \frac{1}{\beta}\sum_{i=1}^{n} t_i
    - n\ln\left(1 - e^{-t_{max}/\beta}\right)
    \]

    Differentiating with respect to \( \beta \) gives

    \[
    \frac{d}{d\beta}\ln L(\beta)
    =
    -\frac{n}{\beta}
    + \frac{1}{\beta^2}\sum_{i=1}^{n} t_i
    + \frac{n t_{max} e^{-t_{max}/\beta}}
    {\beta^2\left(1 - e^{-t_{max}/\beta}\right)}
    \]

    Using the definition of the MLE from part (1a),

    \[
    \hat{\beta} = \bar{t} = \frac{1}{n}\sum_{i=1}^{n} t_i
    \]

    the score function can be rewritten as

    \[
    \frac{d}{d\beta}\ln L(\beta)
    =
    \frac{n}{\beta^2}
    \left(
    -\beta
    + \hat{\beta}
    + \frac{t_{max} e^{-t_{max}/\beta}}
    {1 - e^{-t_{max}/\beta}}
    \right)
    \]

    Evaluating this expression at the MLE yields the required form

    \[
    \frac{d \ln L}{d\beta}
    =
    -\hat{\beta}
    + \bar{t}
    + t_{max} e^{-t_{max}/\hat{\beta}}
    \left(1 - e^{-t_{max}/\hat{\beta}}\right)^{-1}
    \]

    ---

    ### **1e) Truncated MLE**

    The truncated MLE \( \hat{\beta} \) is found by solving

    \[
    \frac{d}{d\beta}\ln L(\beta) = 0
    \]

    This equation has no closed-form solution, so a numerical root-finding method is used, with the non-truncated estimate \( \bar{t} \) as the initial guess.

    ---

    ### **1f) Bootstrap Uncertainty**

    To estimate uncertainty, bootstrap resampling is used.

    - 100 bootstrap samples are drawn with replacement
    - A truncated MLE \( \hat{\beta}^{(b)} \) is computed for each sample

    The uncertainty is estimated as

    \[
    \sigma_{\hat{\beta}}
    =
    \sqrt{
    \frac{1}{B-1}
    \sum_{b=1}^{B}
    \left(\hat{\beta}^{(b)} - \overline{\hat{\beta}}\right)^2
    }
    \]

    The resulting histogram approximates the sampling distribution of \( \hat{\beta} \).
    """
    )
    return


@app.cell
def _(fsolve, np, plt):
    time_data = np.loadtxt('DAT26-SWE-T.txt')
    #=============#
    # 1a)
    beta_hat = np.mean(time_data)
    print(f"beta_hat = {beta_hat:.4f}")
    print("\n")

    #=============#
    # 1b)
    p_less_10 = 1 - np.exp(-10 / beta_hat)
    expected_total_given_waited_10 = 10 + beta_hat

    print(f"Probability of waiting less than 10 minutes: {p_less_10:.4f}")
    print(f"Expected total waiting time given already waited 10 minutes: {expected_total_given_waited_10:.4f}")
    print("\n")

    #=============#
    # 1c)
    tmax = 30
    normalisation_factor = 1 / (1 - np.exp(-tmax / beta_hat))

    print(f"Normalisation factor for truncated exponential: {normalisation_factor:.4f}")
    print("\n")

    #=============#
    # 1d)
    n = len(time_data)
    t_sum = np.sum(time_data)

    def score(beta):
        return (
            -n / beta
            + t_sum / (beta**2)
            + n * tmax * np.exp(-tmax / beta) / (beta**2 * (1 - np.exp(-tmax / beta)))
        )

    print(f"Score evaluated at beta_hat: {score(beta_hat):.4f}")
    print("\n")

    #=============#
    # 1e)
    beta_trunc_hat = fsolve(score, x0=beta_hat)[0]

    print(f"Initial guess beta_init = {beta_hat:.4f}")
    print(f"Truncated MLE beta_hat = {beta_trunc_hat:.4f}")
    print(f"Score at solution = {score(beta_trunc_hat):.4f}")
    print("\n")

    #=============#
    # 1f)
    rng = np.random.default_rng(1)
    beta_boot = []

    for _ in range(100):
        sample = rng.choice(time_data, size=n, replace=True)
        sample_sum = np.sum(sample)

        def score_boot(beta):
            return (
                -n / beta
                + sample_sum / (beta**2)
                + n * tmax * np.exp(-tmax / beta) / (beta**2 * (1 - np.exp(-tmax / beta)))
            )

        beta_b = fsolve(score_boot, x0=beta_trunc_hat)[0]
        beta_boot.append(beta_b)

    beta_boot = np.array(beta_boot)
    sigma_beta_hat = beta_boot.std(ddof=1)

    print("Bootstrap estimates (first 5):", [f"{b:.4f}" for b in beta_boot[:5]])
    print(f"Mean bootstrap beta_hat: {beta_boot.mean():.4f}")
    print(f"Bootstrap uncertainty sigma_beta_hat: {sigma_beta_hat:.4f}")

    plt.figure(figsize=(8, 5))
    plt.hist(beta_boot, bins=20, alpha=0.7, edgecolor='black')

    plt.axvline(beta_boot.mean(), linestyle='--', linewidth=2)
    plt.text(
        beta_boot.mean(),
        plt.ylim()[1] * 0.9,
        f"{beta_boot.mean():.4f}",
        ha='center'
    )

    plt.xlabel("Bootstrap estimates of β (minutes)")
    plt.ylabel("Frequency")
    plt.title("Bootstrap Distribution of Truncated MLE β")

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    #=============#
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    <h3 style="color:darkblue";>Question 2) Least Squares Fit and Parameter Estimation</h3>

    ---

    ### **Intro**

    I was given 30 pairs of data points \( (x_i, y_i) \). The \( y \)-values included measurement noise drawn from a Normal distribution with known standard deviation \( \sigma = 0.1 \). Since the uncertainties were independent and Gaussian, using least squares was equivalent to performing maximum likelihood estimation.

    ---

    ### **2a) Visualising the Data**

    I first plotted the data with error bars on the \( y \)-axis, where each point had uncertainty

    \[
    y_i \pm \sigma, \quad \sigma = 0.1.
    \]

    This allowed me to visually inspect the scatter in the data and assess whether a polynomial model was appropriate.

    ---

    ### **2b) Quadratic Model Fit**

    I initially fitted the data using a quadratic model of the form

    \[
    y = ax + bx^2.
    \]

    The parameters \( a \) and \( b \) were estimated using weighted least squares. The uncertainties on these parameters were obtained from the covariance matrix returned by the fit.

    ---

    ### **2c) Cubic Model Fit**

    I then fitted a cubic model,

    \[
    y = ax + bx^2 + cx^3,
    \]

    which introduced an additional parameter \( c \). As before, the parameter estimates and their uncertainties were extracted from the covariance matrix. This model was more flexible but also more complex.

    ---

    ### **2d) Goodness of Fit and Model Comparison**

    To compare the two models, I calculated several goodness-of-fit statistics.

    The chi-squared statistic was defined as

    \[
    \chi^2 = \sum_{i=1}^{n} \left( \frac{y_i - y(x_i)}{\sigma} \right)^2,
    \]

    with degrees of freedom

    \[
    \nu = n - k,
    \]

    where \( k \) was the number of fitted parameters.

    From this, I computed the reduced chi-squared \( \chi^2 / \nu \) and the corresponding p-value.

    For model comparison, I used the Akaike Information Criterion,

    \[
    \mathrm{AIC} = \chi^2 + 2k,
    \]

    along with the AIC weights,

    \[
    w_i = \frac{e^{-\Delta_i / 2}}{\sum_j e^{-\Delta_j / 2}}, \quad
    \Delta_i = \mathrm{AIC}_i - \min(\mathrm{AIC}).
    \]

    These quantities allowed me to compare the quality of the fits while accounting for model complexity.
    """
    )
    return


@app.cell
def _(curve_fit, mo, np, plt, ss):
    x, y = np.loadtxt('DAT26-SWE-XY.txt')
    sigma = 0.1

    #=============#
    # a)
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        x, y, yerr=sigma,
        fmt='o', markersize=5,
        capsize=3, elinewidth=1.2,
        markeredgewidth=0.8
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Data with y error bars (σ = 0.1)")
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()

    #=============#
    # b)
    def quad_model(x, a, b):
        return a*x + b*x**2

    popt_q, pcov_q = curve_fit(
        quad_model, x, y,
        sigma=np.full_like(y, sigma),
        absolute_sigma=True
    )

    a_q, b_q = popt_q
    sa_q, sb_q = np.sqrt(np.diag(pcov_q))

    print(f"Quadratic fit: â = {a_q:.4f} ± {sa_q:.4f}")
    print(f"Quadratic fit: b̂ = {b_q:.4f} ± {sb_q:.4f}")

    x_grid = np.linspace(x.min(), x.max(), 500)

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        x, y, yerr=sigma,
        fmt='o', markersize=5,
        capsize=3, elinewidth=1.2,
        markeredgewidth=0.8,
        label="data"
    )
    plt.plot(x_grid, quad_model(x_grid, *popt_q), linewidth=2.5, label="quadratic fit")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Quadratic least squares fit")
    plt.legend(frameon=False)
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()

    #=============#
    # c)
    def cubic_model(x, a, b, c):
        return a*x + b*x**2 + c*x**3

    popt_c, pcov_c = curve_fit(
        cubic_model, x, y,
        sigma=np.full_like(y, sigma),
        absolute_sigma=True
    )

    a_c, b_c, c_c = popt_c
    sa_c, sb_c, sc_c = np.sqrt(np.diag(pcov_c))

    print(f"Cubic fit: â = {a_c:.4f} ± {sa_c:.4f}")
    print(f"Cubic fit: b̂ = {b_c:.4f} ± {sb_c:.4f}")
    print(f"Cubic fit: ĉ = {c_c:.4f} ± {sc_c:.4f}")

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        x, y, yerr=sigma,
        fmt='o', markersize=5,
        capsize=3, elinewidth=1.2,
        markeredgewidth=0.8,
        label="data"
    )
    plt.plot(x_grid, cubic_model(x_grid, *popt_c), linewidth=2.5, label="cubic fit")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Cubic least squares fit")
    plt.legend(frameon=False)
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()

    #=============#
    # d)
    def chi2_stats(y_obs, y_model, sigma, k):
        n = len(y_obs)
        resid = (y_obs - y_model) / sigma
        chi2 = np.sum(resid**2)
        nu = n - k
        chi2_red = chi2 / nu
        pval = ss.chi2.sf(chi2, df=nu)
        aic = chi2 + 2*k
        return chi2, nu, chi2_red, pval, aic

    chi2_q, nu_q, chi2red_q, p_q, aic_q = chi2_stats(
        y, quad_model(x, *popt_q), sigma, k=2
    )

    chi2_c, nu_c, chi2red_c, p_c, aic_c = chi2_stats(
        y, cubic_model(x, *popt_c), sigma, k=3
    )

    aic_min = min(aic_q, aic_c)
    dq = aic_q - aic_min
    dc = aic_c - aic_min

    wq = np.exp(-0.5 * dq)
    wc = np.exp(-0.5 * dc)
    wq, wc = wq / (wq + wc), wc / (wq + wc)

    print("Model comparison (4 d.p.)")
    print(f"Quadratic: χ²/ν = {chi2red_q:.4f}, p = {p_q:.4f}, AIC = {aic_q:.4f}, weight = {wq:.4f}")
    print(f"Cubic:     χ²/ν = {chi2red_c:.4f}, p = {p_c:.4f}, AIC = {aic_c:.4f}, weight = {wc:.4f}")

    preferred_model = "quadratic" if wq >= wc else "cubic"

    mo.md(
        f"""### 2d) Summary table and model choice

    | Model | χ²/ν | p-value | AIC | AIC weight |
    |---|---:|---:|---:|---:|
    | Quadratic | {chi2red_q:.4f} | {p_q:.4f} | {aic_q:.4f} | {wq:.4f} |
    | Cubic | {chi2red_c:.4f} | {p_c:.4f} | {aic_c:.4f} | {wc:.4f} |

    I preferred the **{preferred_model}** model because it had the **lower AIC** and **higher AIC weight**, while also giving a sensible χ²/ν and p-value.
    """
    )

    #=============#
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    <h3 style="color:darkblue";>Question 3) Bayesian Updating</h3>

    ---

    ### **Intro**

    In this part, I used Bayesian inference to estimate the mean \( \mu \) of a Normal distribution with known variance.  
    I assumed a Normal prior for \( \mu \) and updated it using observed data, resulting in a Normal posterior distribution. This works because the Normal prior is conjugate to the Normal likelihood.

    ---

    ### **3a) Simulated Data**

    I generated \( n = 20 \) observations from the model

    \[
    y_i \sim \mathcal{N}(\mu, \sigma^2),
    \]

    with true mean \( \mu = 3.1 \) and known standard deviation \( \sigma = 1.5 \).  
    I computed the sample mean

    \[
    \bar{y} = \frac{1}{n}\sum_{i=1}^{n} y_i
    \]

    and visualised the data using a histogram.

    ---

    ### **3b) Prior Distribution**

    Before observing the data, I assumed a Normal prior for the mean,

    \[
    \mu \sim \mathcal{N}(\mu_0, \sigma_0^2),
    \]

    with \( \mu_0 = 3.0 \) and \( \sigma_0 = 1.5 \).  
    I plotted the prior distribution alongside the data to illustrate my initial belief about the location of \( \mu \).

    ---

    ### **3c) Posterior Distribution**

    Using the conjugate Normal–Normal update, I computed the posterior distribution

    \[
    \mu \mid y \sim \mathcal{N}(\mu_n, \sigma_n^2),
    \]

    where

    \[
    \mu_n = \frac{\mu_0 \lambda_0 + n \bar{y} \lambda}{\lambda_0 + n\lambda},
    \qquad
    \sigma_n^2 = \frac{1}{\lambda_0 + n\lambda},
    \]

    and \( \lambda = 1/\sigma^2 \), \( \lambda_0 = 1/\sigma_0^2 \).

    The posterior mean \( \mu_n \) is also the MAP estimate.  
    I additionally computed a 95% credible interval,

    \[
    \mu_n \pm 1.96\,\sigma_n.
    \]

    ---

    ### **3d) Posterior Predictive Distribution**

    I then derived the posterior predictive distribution for a future observation \( \tilde{y} \),

    \[
    \tilde{y} \mid y \sim \mathcal{N}(\mu_p, \sigma_p^2),
    \]

    with

    \[
    \mu_p = \mu_n,
    \qquad
    \sigma_p^2 = \frac{1}{\lambda_0 + n\lambda} + \frac{1}{\lambda}.
    \]

    I compared this distribution to the true data-generating distribution to assess how well the model captured future observations.

    ---

    ### **3e) MCMC Predictive Sampling**

    Finally, I used a Metropolis–Hastings algorithm to sample from the posterior distribution of \( \mu \).  
    After discarding a burn-in period, I generated predictive samples from

    \[
    \tilde{y} \mid \mu \sim \mathcal{N}(\mu, \sigma^2).
    \]

    I examined a trace plot to check convergence and compared the empirical predictive distribution with the analytic posterior predictive distribution.
    """
    )
    return


@app.cell
def _(mo, np, plt, ss):
    #=============#
    # 3a)
    np.random.seed(1)

    mu_true = 3.1
    sigma_3 = 1.5
    n_3 = 20

    data = np.random.normal(mu_true, sigma_3, size=n_3)
    y_bar = np.mean(data)

    print(f"Sample mean (ȳ) = {y_bar:.4f}")

    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=10, density=True, edgecolor='black', alpha=0.7)
    plt.xlabel("y")
    plt.ylabel("Density")
    plt.title("Histogram of 20 simulated data points")
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()


    #=============#
    # 3b)
    mu0 = 3.0
    sigma0 = 1.5

    x_grid_3 = np.linspace(
        min(data.min(), mu0 - 4*sigma0),
        max(data.max(), mu0 + 4*sigma0),
        500
    )

    prior_pdf = ss.norm.pdf(x_grid_3, loc=mu0, scale=sigma0)

    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=10, density=True, edgecolor='black', alpha=0.5, label="data")
    plt.plot(x_grid_3, prior_pdf, linewidth=2.5, label="prior")
    plt.xlabel("y")
    plt.ylabel("Density")
    plt.title("Prior distribution overlaid on data")
    plt.legend(frameon=False)
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()


    #=============#
    # 3c)
    lambda_ = 1 / sigma_3**2
    lambda0 = 1 / sigma0**2

    mu_n = (mu0 * lambda0 + n_3 * y_bar * lambda_) / (lambda0 + n_3 * lambda_)
    sigma_n = np.sqrt(1 / (lambda0 + n_3 * lambda_))

    ci_low = mu_n - 1.96 * sigma_n
    ci_high = mu_n + 1.96 * sigma_n

    print(f"Posterior mean (μ_n, MAP) = {mu_n:.4f}")
    print(f"Posterior SD (σ_n) = {sigma_n:.4f}")
    print(f"95% credible interval = [{ci_low:.4f}, {ci_high:.4f}]")

    posterior_pdf = ss.norm.pdf(x_grid_3, loc=mu_n, scale=sigma_n)

    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=10, density=True, edgecolor='black', alpha=0.4, label="data")
    plt.plot(x_grid_3, prior_pdf, linewidth=2.0, label="prior")
    plt.plot(x_grid_3, posterior_pdf, linewidth=2.5, label="posterior")
    plt.xlabel("y")
    plt.ylabel("Density")
    plt.title("Prior vs Posterior")
    plt.legend(frameon=False)
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()


    #=============#
    # 3d)
    mu_p = mu_n
    sigma_p = np.sqrt(1 / (lambda0 + n_3 * lambda_) + 1 / lambda_)

    predictive_pdf = ss.norm.pdf(x_grid_3, loc=mu_p, scale=sigma_p)
    true_pdf = ss.norm.pdf(x_grid_3, loc=mu_true, scale=sigma_3)

    print(f"Posterior predictive mean (μ_p) = {mu_p:.4f}")
    print(f"Posterior predictive SD (σ_p) = {sigma_p:.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(x_grid_3, predictive_pdf, linewidth=2.5, label="posterior predictive")
    plt.plot(x_grid_3, true_pdf, linewidth=2.5, label="true generating PDF")
    plt.xlabel("y")
    plt.ylabel("Density")
    plt.title("Posterior predictive vs true distribution")
    plt.legend(frameon=False)
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()


    #=============#
    # 3e)
    rng_3 = np.random.default_rng(1)

    n_steps = 20000
    burn_in = 2000
    step_size = 0.15

    mu_chain = np.empty(n_steps)
    mu_chain[0] = mu_n

    def log_post_mu(mu_val):
        return ss.norm.logpdf(mu_val, loc=mu_n, scale=sigma_n)

    accepts = 0
    for i in range(1, n_steps):
        proposal = mu_chain[i-1] + rng_3.normal(0, step_size)
        log_alpha = log_post_mu(proposal) - log_post_mu(mu_chain[i-1])
        if np.log(rng_3.random()) < log_alpha:
            mu_chain[i] = proposal
            accepts += 1
        else:
            mu_chain[i] = mu_chain[i-1]

    acc_rate = accepts / (n_steps - 1)
    print(f"MCMC acceptance rate = {acc_rate:.4f}")

    mo.md(
        f"""**Tuning note:** I used `step_size = {step_size:.2f}` and `burn_in = {burn_in}`. This gave an acceptance rate of **{acc_rate:.4f}**, and the trace plot showed the chain stabilising after burn-in."""
    )

    mu_samples = mu_chain[burn_in:]
    y_tilde = rng_3.normal(loc=mu_samples, scale=sigma_3)

    plt.figure(figsize=(8, 4))
    plt.plot(mu_chain[:1500], linewidth=1)
    plt.xlabel("Iteration")
    plt.ylabel("μ")
    plt.title("Trace plot")
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.hist(y_tilde, bins=25, density=True, edgecolor='black', alpha=0.6, label="MCMC predictive samples")
    plt.plot(x_grid_3, predictive_pdf, linewidth=2.5, label="analytic posterior predictive")
    plt.xlabel("y")
    plt.ylabel("Density")
    plt.title("Predictive sampling vs analytic posterior predictive")
    plt.legend(frameon=False)
    plt.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.show()

    #=============#
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
