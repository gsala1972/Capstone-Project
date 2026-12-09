# Black-Box Optimisation (BBO) Capstone Project

## 1. Project Overview
This repository documents my iterative machine learning solution to an eight-function **Black-Box Optimisation (BBO)** challenge. The objective is to locate the global maximum of eight unknown mathematical functions across varying dimensions (2D to 8D) without access to underlying equations, analytical gradients, or noise distributions.

* **Real-World Relevance:** Many applied ML and engineering tasks—such as hyperparameter tuning, drug discovery, and industrial process calibration—involve expensive, noisy evaluations where gradients are unavailable. BBO provides a principled framework for sample-efficient decision-making under uncertainty.
* **Career Impact:** Building an end-to-end BBO pipeline demonstrates my ability to design leak-free cross-validation workflows, calibrate probabilistic surrogate models on sparse datasets, and balance competing exploration–exploitation trade-offs in high-stakes environments.

---

## 2. Inputs and Outputs
The optimisation loop interacts with an evaluation portal via a strict weekly query-response cycle:

* **Inputs (Queries):** A continuous $d$-dimensional vector $\mathbf{x} \in [0, 1]^d$ (where $d \in \{2, 3, 4, 5, 6, 8\}$), formatted to six decimal places and hyphen-delimited.
  * *Example 2D Input (Function 1):* `0.739018-0.766402`
  * *Example 4D Input (Function 4):* `0.440428-0.425455-0.378357-0.397087`
* **Outputs (Observations):** A scalar performance signal $y = f(\mathbf{x}) + \epsilon$ returned after each submission, subject to potential observation noise and extreme scaling across functions.
  * *Example Output (Function 8, Round 1):* `9.975144`

---

## 3. Challenge Objectives
* **Primary Goal:** **Maximise** the output value $y$ for each of the eight target functions.
* **Key Constraints & Landscape Challenges:**
  * **Strict Query Budget:** Only one query per function is permitted per round, starting from tiny initial datasets (10 to 40 points).
  * **Diverse Topologies:** Exploratory analysis revealed vastly different response surfaces—including flat "needle-in-a-haystack" plateaus (`F1`, `F7`), steep exponential peaks spanning four orders of magnitude (`F5`), and noisy multimodal terrains (`F4`, `F8`).

---

## 4. Technical Approach
To handle sparse data and quantify uncertainty, I implemented **Bayesian Optimisation** using anisotropic Automatic Relevance Determination (ARD) **Gaussian Process Regressors** (`Matérn` kernels across `F1`–`F8`, with `WhiteKernel` noise handling specifically on noisy functions `F2`, `F3`, `F6`, and `F8`, and numerical `alpha` jitter on `F1`, `F4`, `F5`, and `F7`) paired with multi-start `L-BFGS-B` acquisition polishing.

### Strategy Evolution (Rounds 1–3)
* **Round 1 (Baseline Surrogates & Strong Exploitation):** Inspected output distributions and applied domain-specific target transformations (`log10` for `F1`, `log` for `F5`/`F7`, and log-barrier `-log(-y)` for negative outputs in `F3`/`F6`). Fitted baseline ARD-GPs (`WhiteKernel` on `F2`, `F3`, and `F8`) and maximised **Expected Improvement (EI)** with low exploration ($\xi = 0.01$), immediately achieving record highs on `F4` (0.2596), `F6` (-0.4722), and `F8` (9.9751).
* **Round 2 (Cross-Validation & Adaptive Exploration):** Introduced leak-free **Leave-One-Out CV** (`F1`–`F2`) and **5-Fold CV** (`F3`–`F8`) to calibrate length-scale bounds, `WhiteKernel` noise bounds, and log floors (`y_floor`) after noticing boundary clamping (`0.0` or `1.0`) in Round 1. Split $\xi$ dynamically: raising exploration ($\xi = 0.05$) on stagnant functions (`F1`–`F3`, `F5`, `F7`) while maintaining tight exploitation ($\xi = 0.015$) on improving ones—pushing `F4` to 0.5331 and `F5` to 1313.82.
* **Round 3 (10-Fold CV Tuning, UCB Benchmarking & Two-Stage Roadmap):** Upgraded to **10-Fold CV** (`F8` reaching $R^2 > 0.98$, RMSE = 0.1422), added `WhiteKernel` noise handling to `F6`, benchmarked **Upper Confidence Bound (UCB)** against EI (retaining EI on `F8` where UCB over-rewarded corner uncertainty), and tightened $\xi \in [0.005, 0.015]$ for precision exploitation.

### Balancing Exploration & Exploitation
Instead of relying on a one-size-fits-all rule, I adjust how much I explore new areas versus refine known good ones based on three factors: how confident my cross-validated model is in its predictions, which input variables actually affect the score, and whether my previous guesses improved on past records.

Next, I plan to add a **two-stage filtering step** using a Support Vector Machine (SVM) classifier before running my main prediction model. On mostly flat functions like Function 1, this filter will act as a gatekeeper—blocking out dead zones and focusing the search strictly on areas with real signal. On complex, multi-variable functions like Functions 7 and 8, it will quickly screen out poor candidate points so my main model can spend its effort refining only the most promising regions.
