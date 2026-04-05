# FER-CDEEPSO: Multimodal Optimization Algorithm

This repository contains the official implementation of **FER-CDEEPSO**, a hybrid metaheuristic algorithm designed for multimodal optimization. The algorithm integrates niche strategies based on the **Fitness Euclidean-distance Ratio (FER)** metric into the Canonical Differential Evolutionary Particle Swarm Optimization (C-DEEPSO) architecture.

This project was developed as a Bachelor's Thesis in Computer Science at the Federal University of Rio de Janeiro (UFRJ).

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

To run the algorithms and the statistical analysis suite, you need Python 3.8+ and the following libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn scikit-posthocs
```

## 🖥️ Usage

### 1. Running the Experiments

The main script is set up to run batch experiments across all defined benchmark functions and population sizes (50 to 300). It automatically saves the results as `.pkl` files acting as checkpoints.

```bash
python fer_cdeepso.py
```

*Note: If the execution is interrupted, restarting the script will automatically skip the functions that have already been processed and saved.*

### 2. Statistical Analysis

Once the `.pkl` files are generated, you can run the statistical analysis module. It extracts the metrics and applies the **Friedman Test** followed by the **Nemenyi Post-hoc Test** to determine statistical significance.

The statistical engine reads directly from the saved pickles:

```python
# The statistical execution block is located at the bottom of the main script
# It will output the results directly to the console and can optionally save to CSV.
```

## 📊 Metrics Evaluated

* **Success Rate (SR):** Percentage of runs where all known global optima were successfully found within a specific tolerance ($\epsilon$).
* **Mean Optima Found:** Average number of global optima identified across all runs.
* **Minimum Evaluations (Computational Cost):** Number of evaluations required to locate all global optima.
* **Optima-Centroid Distance:** The Euclidean distance between the real optima coordinates and the algorithm's final clustered centroids (measures niche cohesion).

## 👨‍💻 Authors

* **Daniel Arruda Ponte** - [GitHub](https://github.com/danielshz)
* **Dhener Rosemiro Silva** - [GitHub](https://github.com/Dhener)
* **Advisor:** Prof. Carolina Gil Marcelino
* **Institution:** Federal University of Rio de Janeiro (UFRJ) - Institute of Computing.