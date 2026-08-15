# FER-CDEEPSO: Multimodal Optimization Algorithm

This repository contains the official implementation of **FER-CDEEPSO**, a hybrid metaheuristic algorithm designed for multimodal optimization. The algorithm integrates niche strategies based on the **Fitness Euclidean-distance Ratio (FER)** metric into the Canonical Differential Evolutionary Particle Swarm Optimization (C-DEEPSO) architecture.

## 📖 Overview

Standard optimization algorithms often struggle with multimodal problems, prematurely converging to a single global optimum and losing population diversity.

FER-CDEEPSO addresses this by modifying both the social and cognitive components of the standard C-DEEPSO algorithm:
* **Social Component (FER-PSO):** Instead of being attracted to a single global best, particles are attracted to their most fit and closest neighbor defined by the FER metric.
* **Cognitive Component (FER-DE + Crowding):** Uses FER-based probabilistic roulette selection for Differential Evolution mutation, paired with a spatial Crowding mechanism to ensure new solutions only replace similar individuals in the search space.
* **Optima Extraction:** Employs K-Means clustering dynamically tuned by the Silhouette Method (with an Elite Split strategy) to automatically identify and extract multiple global optima at the end of the evolutionary process.

## 🚀 Features

The repository includes the implementation of four algorithms for comparative analysis:
1. **FER-CDEEPSO:** The complete proposed algorithm.
2. **CDEEPSO FER-DE:** Modifies only the cognitive component.
3. **CDEEPSO FER-PSO:** Modifies only the social component.
4. **FER-DE:** The baseline state-of-the-art niche algorithm.

### Benchmark Functions
The algorithms are pre-configured to be tested against 7 classic multimodal benchmark functions:
* Rastrigin
* Himmelblau
* Six-Hump Camel Back
* Shubert
* Branin
* Holder Table
* Hartmann 6

## 🛠️ Installation & Dependencies

To run the algorithms and the statistical analysis suite, you need Python 3.8+ and the libraries listed in the `requirements.txt` file.

You can install them via pip:

    pip install -r requirements.txt

## 🖥️ Usage

### 1. Running the Experiments

The main script is set up to run batch experiments across all defined benchmark functions and population sizes (50 to 300). It automatically saves the results as `.pkl` files acting as checkpoints.

    python fer_cdeepso.py

*Note: If the execution is interrupted, restarting the script will automatically skip the functions that have already been processed and saved.*

### 2. Statistical Analysis

Once the `.pkl` files are generated, the script automatically runs the statistical analysis module. It extracts the metrics and applies the **Friedman Test** followed by the **Nemenyi Post-hoc Test** to determine statistical significance. The statistical engine reads directly from the saved pickles and outputs the results to the console.

## ♻️ Reproducibility

Two defects were fixed after the thesis was written, so **this version does not
reproduce the exact numbers reported in the thesis**. To rerun the original
experiments, check out the commit tagged `thesis-results`.

* **Weight mutation.** `_mutate_weights` used the already-mutated weights as the
  base, which turned the intended per-iteration perturbation
  (`w̃ = w + τ·N(0,1)`) into an unbounded random walk. Over a full run the
  inertia weight drifted several units away from its configured value and
  frequently became negative. It now always perturbs the configured base.
* **Broken batch runner.** `run_experiments` passed a `clustering_method`
  argument that no constructor accepts, so `python fer_cdeepso.py` raised
  `TypeError` for every benchmark function.

## 📊 Metrics Evaluated

* **Success Rate (SR):** Percentage of runs where all known global optima were successfully found within a specific tolerance.
* **Mean Optima Found:** Average number of global optima identified across all runs.
* **Minimum Evaluations (Computational Cost):** Number of evaluations required to locate all global optima.
* **Optima-Centroid Distance:** The Euclidean distance between the real optima coordinates and the algorithm's final clustered centroids (measures niche cohesion).