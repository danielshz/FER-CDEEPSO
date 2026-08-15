# -*- coding: utf-8 -*-
"""
# IMPORTS
"""

import os
import time
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from itertools import combinations
from scipy.stats import friedmanchisquare
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning

import scikit_posthocs as sp

warnings.filterwarnings("ignore", message="'force_all_finite' was renamed to 'ensure_all_finite'")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

"""# OBJECTIVE FUNCTIONS"""

def rosenbrock_nd(X, a=1, b=100):
    if X.ndim == 1:
        X = X[np.newaxis, :]
    return np.sum((a - X[:, :-1])**2 + b * (X[:, 1:] - X[:, :-1]**2)**2, axis=1)

def rastrigin_nd(X, A=10):
    if X.ndim == 1:
        X = X[np.newaxis, :]
    D = X.shape[1]
    return A * D + np.sum(X**2 - A * np.cos(2 * np.pi * X), axis=1)

def styblinski_tang_nd(X):
    """
    Styblinski-Tang function in N dimensions.
    Typical domain: [-5, 5]
    Global minimum: f(x) ≈ -39.166 * D at x_i ≈ -2.903534
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    return 0.5 * np.sum(X**4 - 16*X**2 + 5*X, axis=1)

def levy_nd(X):
    """
    Levy function in N dimensions.
    Typical domain: [-10, 10]
    Global minimum: f(x) = 0 at x_i = 1
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    w = 1 + (X - 1) / 4
    term1 = np.sin(np.pi * w[:, 0])**2
    term3 = (w[:, -1] - 1)**2 * (1 + np.sin(2 * np.pi * w[:, -1])**2)
    term2 = np.sum((w[:, :-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1)**2), axis=1)
    return term1 + term2 + term3

def himmelblau(X):
    """
    Himmelblau function (2D benchmark).
    Typical domain: [-5, 5] x [-5, 5]
    4 global minima at f(x,y) = 0
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    x, y = X[:, 0], X[:, 1]
    return (x**2 + y - 11)**2 + (x + y**2 - 7)**2

def six_hump_camel(X):
    """
    Six-Hump Camel Back function (2D).
    Typical domain: [-3, 3] x [-2, 2]
    2 global minima at f ≈ -1.0316.
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    x, y = X[:, 0], X[:, 1]
    return (4 - 2.1*x**2 + (x**4)/3)*x**2 + x*y + (-4 + 4*y**2)*y**2

def shubert(X):
    """
    Shubert function (2D).
    Typical domain: [-10, 10] x [-10, 10]
    18 global minima at f ≈ -186.7309.
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    x, y = X[:, 0], X[:, 1]
    sum_x = np.sum([i*np.cos((i+1)*x + i) for i in range(1,6)], axis=0)
    sum_y = np.sum([i*np.cos((i+1)*y + i) for i in range(1,6)], axis=0)
    return sum_x * sum_y

def branin(X):
    """
    Branin function (2D).
    Typical domain: x ∈ [-5, 10], y ∈ [0, 15]
    3 global minima at f ≈ 0.3979.
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    x, y = X[:, 0], X[:, 1]
    a, b, c, r, s, t = 1, 5.1 / (4*np.pi**2), 5 / np.pi, 6, 10, 1 / (8*np.pi)
    return a*(y - b*x**2 + c*x - r)**2 + s*(1 - t)*np.cos(x) + s

def holder_table(X):
    """
    Hölder Table function (2D).
    Typical domain: [-10, 10] x [-10, 10]
    4 global minima at f ≈ -19.2085.
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    x, y = X[:, 0], X[:, 1]
    return -np.abs(np.sin(x)*np.cos(y)*np.exp(np.abs(1 - np.sqrt(x**2 + y**2)/np.pi)))

def hartmann6(X):
    """
    Hartmann 6-dimensional function.
    Typical domain: [0, 1]^6
    Global minimum ≈ -3.32237.
    """
    if X.ndim == 1:
        X = X[np.newaxis, :]
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[10, 3, 17, 3.5, 1.7, 8],
                  [0.05, 10, 17, 0.1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8],
                  [17, 8, 0.05, 10, 0.1, 14]])
    P = 1e-4*np.array([[1312, 1696, 5569, 124, 8283, 5886],
                       [2329, 4135, 8307, 3736, 1004, 9991],
                       [2348, 1451, 3522, 2883, 3047, 6650],
                       [4047, 8828, 8732, 5743, 1091, 381]])
    outer = np.zeros(X.shape[0])
    for i in range(4):
        inner = np.sum(A[i] * (X - P[i])**2, axis=1)
        outer += alpha[i] * np.exp(-inner)
    return -outer

"""# OPTIMIZATION ALGORITHMS

## FER-DE
"""

class FER_DE:
    """
    FER-DE (Clustering & Elite Mode support, K-Means only)
    """
    def __init__(self, objective_function, dimensions, bounds, NP, NMaxFitEval,
                 CR=0.1, de_strategy='DE/rand/1',
                 clustering_mode='normal',
                 elite_threshold=5e-1,
                 split_threshold=1e-2,
                 seed=None):

        if seed is not None:
            np.random.seed(seed)

        self.obj_fn = objective_function
        self.D = dimensions
        self.NP = NP
        self.NMaxFitEval = NMaxFitEval
        self.CR = CR
        self.de_strategy = de_strategy

        if clustering_mode not in ['elite_split', 'normal']:
             raise ValueError(f"Unknown clustering mode: {clustering_mode}. Use 'elite_split' or 'normal'.")

        self.clustering_mode = clustering_mode
        self.elite_threshold = elite_threshold
        self.split_threshold = split_threshold

        self._k_needed = {
            'DE/best/1': 3,
            'DE/rand/1': 3,
            'DE/current-to-best/2': 3,
            'DE/best/2': 5,
            'DE/rand/2': 5
        }

        if self.de_strategy not in self._k_needed:
            raise ValueError(f"Unknown DE strategy: {self.de_strategy}")

        self.bounds = np.array(bounds)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]

        self.positions = np.random.uniform(self.lower, self.upper, (self.NP, self.D))
        self.fitnesses = self._evaluate(self.positions)
        self.evaluations_count = self.NP

        best_idx = np.argmin(self.fitnesses)
        self.global_best_position = self.positions[best_idx].copy()
        self.global_best_fitness = self.fitnesses[best_idx]

        self.convergence_history = [(self.evaluations_count, self.global_best_fitness, self.positions)]

    def _evaluate(self, positions):
        if positions.ndim == 1:
            positions = positions[np.newaxis, :]
        fitness_values = self.obj_fn(positions)
        return np.atleast_1d(fitness_values)

    def _calculate_prob_matrix(self):
        try:
            worst_fitness = np.max(self.fitnesses)
        except ValueError:
            worst_fitness = 0.0

        dists = np.linalg.norm(self.positions[:, None, :] - self.positions[None, :, :], axis=2)

        if self.NP > 1:
            avg_dists = np.sum(dists, axis=1) / (self.NP - 1)
        else:
            avg_dists = np.zeros(1)

        fer_num = worst_fitness - self.fitnesses[None, :]
        fer_den = dists.copy()
        np.fill_diagonal(fer_den, np.inf)

        with np.errstate(divide='ignore', invalid='ignore'):
            prob_matrix = fer_num / fer_den

        prob_matrix = np.nan_to_num(prob_matrix, nan=0.0, posinf=0.0, neginf=0.0)

        if self.NP > 1:
            mask = (dists >= avg_dists[:, None])
            prob_matrix[mask] = 0.0

        prob_matrix[prob_matrix < 0] = 0.0
        row_sums = np.sum(prob_matrix, axis=1, keepdims=True)
        all_zero_mask = (row_sums == 0)

        if self.NP > 0:
            prob_matrix[all_zero_mask.flatten()] = 1.0 / self.NP
            row_sums[all_zero_mask] = 1.0
            safe_row_sums = np.where(row_sums == 0, 1, row_sums)
            prob_matrix = prob_matrix / safe_row_sums
        else:
            prob_matrix = np.array([[]])

        return prob_matrix

    def _vectorized_roulette_select(self, prob_matrix, k):
        cum_probs = np.cumsum(prob_matrix, axis=1)

        if cum_probs.shape[1] > 0:
            cum_probs[:, -1] = np.maximum(cum_probs[:, -1], 1.0)

        rand_vals = np.random.rand(self.NP, k)
        indices = (rand_vals[..., None] > cum_probs[:, None, :]).sum(axis=2)
        indices = np.clip(indices, 0, max(0, self.NP - 1))

        return indices

    def _generate_all_mutants(self, prob_matrix):
        k = self._k_needed[self.de_strategy]
        indices = self._vectorized_roulette_select(prob_matrix, k)

        if indices.size == 0:
            return np.array([]).reshape(0, self.D)

        selected_positions = self.positions[indices]
        F1 = np.random.rand(self.NP, self.D)
        F2 = np.random.rand(self.NP, self.D)
        v_p = np.zeros((self.NP, self.D))

        if self.de_strategy == 'DE/best/1':
            x_best, x_r1, x_r2 = [selected_positions[:, i] for i in range(3)]
            v_p = x_best + F1 * (x_r1 - x_r2)
        elif self.de_strategy == 'DE/rand/1':
            x_r1, x_r2, x_r3 = [selected_positions[:, i] for i in range(3)]
            v_p = x_r1 + F1 * (x_r2 - x_r3)
        elif self.de_strategy == 'DE/current-to-best/2':
            x_best, x_r1, x_r2 = [selected_positions[:, i] for i in range(3)]
            v_p = self.positions + F1 * (x_best - self.positions + x_r1 - x_r2)
        elif self.de_strategy == 'DE/best/2':
            x_best, x_r1, x_r2, x_r3, x_r4 = [selected_positions[:, i] for i in range(5)]
            v_p = x_best + F1 * (x_r1 - x_r2) + F2 * (x_r3 - x_r4)
        elif self.de_strategy == 'DE/rand/2':
            x_r1, x_r2, x_r3, x_r4, x_r5 = [selected_positions[:, i] for i in range(5)]
            v_p = x_r1 + F1 * (x_r2 - x_r3) + F2 * (x_r4 - x_r5)

        return v_p

    def _vectorized_crossover(self, target_vectors, mutant_vectors):
        mutant_bounded = np.clip(mutant_vectors, self.lower, self.upper)

        if target_vectors.shape[0] == 0:
             return target_vectors

        rand_matrix = np.random.rand(self.NP, self.D)
        j_rand = np.random.randint(0, self.D, self.NP)
        mask = (rand_matrix < self.CR)

        j_rand_mask = np.zeros_like(mask, dtype=bool)
        j_rand_mask[np.arange(self.NP), j_rand] = True

        final_mask = mask | j_rand_mask

        offspring = np.where(final_mask, mutant_bounded, target_vectors)
        offspring = np.clip(offspring, self.lower, self.upper)

        return offspring

    def _kmeans_clustering_with_silhouette(self, positions, evaluations, k_max=20, silhouette_threshold=0.45):
        n_samples = len(positions)

        if n_samples == 0:
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])
        if n_samples == 1:
            return 1, np.zeros(1, dtype=int), positions, evaluations, positions

        max_k = min(k_max, n_samples - 1)
        best_k = 1
        best_labels = np.zeros(n_samples, dtype=int)
        best_model = KMeans(n_clusters=1, n_init='auto', random_state=0).fit(positions)

        if max_k < 2:
            print(f"⚠️ KMeans: k <= 1 (samples={n_samples}). k=1.")
        else:
            silhouette_scores = []; models = []; valid_k_found = False
            for k_test in range(2, max_k + 1):
                unique_points = len(np.unique(positions, axis=0))
                if k_test > unique_points:
                    continue
                try:
                    kmeans = KMeans(n_clusters=k_test, n_init='auto', random_state=0)
                    labels = kmeans.fit_predict(positions)
                except Exception as e:
                    print(f"KMeans Error (k={k_test}): {e}. Skipping k.")
                    continue
                try:
                    num_labels_found = len(set(labels))
                    if num_labels_found > 1:
                        score = silhouette_score(positions, labels); valid_k_found = True
                    else:
                        score = -1.0
                except ValueError:
                    score = -1.0

                silhouette_scores.append(round(score, 4))
                models.append((k_test, kmeans, labels))

            if valid_k_found and silhouette_scores and np.max(silhouette_scores) > -1.0:
                best_idx = int(np.argmax(silhouette_scores))
                best_k_cand, best_model_cand, best_labels_cand = models[best_idx]
                best_silhouette = silhouette_scores[best_idx]

                print(f"🔹 Normal KMeans: k={best_k_cand} (Best Silhouette = {best_silhouette:.4f})")

                if best_silhouette >= silhouette_threshold:
                    best_k = best_k_cand; best_labels = best_labels_cand; best_model = best_model_cand
                else:
                    print(f"⚠️ Low Normal KMeans Silhouette ({best_silhouette:.4f} < {silhouette_threshold}). k=1.")
            else:
                print(f"⚠️ Normal KMeans: k > 1 invalid. k=1.")

        best_positions, best_evaluations = [], []
        if best_k > 0:
            valid_clusters = [cid for cid in range(best_k) if np.any(best_labels == cid)]
            for cluster_id in valid_clusters:
                indices = np.where(best_labels == cluster_id)[0]
                if len(indices) == 0:
                    continue
                cluster_evals = evaluations[indices]
                best_idx_in_cluster = indices[np.argmin(cluster_evals)]
                best_positions.append(positions[best_idx_in_cluster])
                best_evaluations.append(evaluations[best_idx_in_cluster])

        centroids = best_model.cluster_centers_ if hasattr(best_model, 'cluster_centers_') else np.array([])
        if best_k == 1 and len(positions) > 0 and centroids.size == 0:
            centroids = np.array([np.mean(positions, axis=0)])

        return best_k, best_labels, np.array(best_positions), np.array(best_evaluations), centroids

    def _kmeans_clustering_with_split(self, positions, evaluations, k_max=20, silhouette_threshold=0.45, split_threshold=1e-2):
        n_samples = len(positions)

        if n_samples == 0:
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])
        if n_samples == 1:
            return 1, np.zeros(1, dtype=int), positions, evaluations, positions

        max_k = min(k_max, n_samples - 1)
        initial_best_k = 1; initial_best_labels = np.zeros(n_samples, dtype=int)

        try:
            initial_best_model = KMeans(n_clusters=1, n_init='auto', random_state=0).fit(positions)
        except Exception as e:
            print(f"KMeans Error (k=1) during Split: {e}. Returning k=0.")
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])

        if max_k >= 2:
            silhouette_scores = []; models = []; valid_k_found = False

            for k_test in range(2, max_k + 1):
                unique_points = len(np.unique(positions, axis=0))
                if k_test > unique_points:
                    continue
                try:
                    kmeans = KMeans(n_clusters=k_test, n_init='auto', random_state=0)
                    labels = kmeans.fit_predict(positions)
                except Exception as e:
                    print(f"KMeans Error (k={k_test}) during Split: {e}. Skipping k.")
                    continue
                try:
                    num_labels_found = len(set(labels))
                    if num_labels_found > 1:
                        score = silhouette_score(positions, labels); valid_k_found = True
                    else:
                        score = -1.0
                except ValueError:
                    score = -1.0

                silhouette_scores.append(round(score, 4)); models.append((k_test, kmeans, labels))

            if valid_k_found and silhouette_scores and np.max(silhouette_scores) > -1.0:
                best_idx = int(np.argmax(silhouette_scores))
                initial_best_k, initial_best_model, initial_best_labels = models[best_idx]
                best_silhouette = silhouette_scores[best_idx]
                print(f"🔹 K-Means Split (initial): k={initial_best_k} (Best Silhouette = {best_silhouette:.4f})")
            else:
                print(f"⚠️ K-Means Split (initial): k > 1 invalid. Starting with k=1.")

        final_labels = initial_best_labels.copy()
        next_new_cluster_id = initial_best_k

        for c in range(initial_best_k):
            indices_in_c = np.where(initial_best_labels == c)[0]
            if len(indices_in_c) <= 1: continue

            positions_in_c = positions[indices_in_c]
            try:
                dist_matrix_c = squareform(pdist(positions_in_c))
                adjacency_matrix = dist_matrix_c <= split_threshold
                n_components, component_labels = connected_components(csgraph=adjacency_matrix, directed=False, return_labels=True)

                if n_components > 1:
                    print(f"   Splitting KMeans cluster {c} -> {n_components} components (thr={split_threshold:.1E})")
                    for comp_label in range(1, n_components):
                        sub_cluster_indices_in_c = np.where(component_labels == comp_label)[0]
                        orig_indices_to_relabel = indices_in_c[sub_cluster_indices_in_c]
                        final_labels[orig_indices_to_relabel] = next_new_cluster_id
                        next_new_cluster_id += 1
            except ImportError:
                print("Warning: Scipy not found, skipping cluster split step.")
                break
            except Exception as e:
                print(f"Error during cluster split {c}: {e}")

        final_k = len(set(l for l in final_labels if l != -1))
        best_positions_final, best_evaluations_final, centroids_final = [], [], []

        if final_k > 0:
            current_centroids = []
            for c_id in range(next_new_cluster_id):
                indices_final = np.where(final_labels == c_id)[0]
                if len(indices_final) > 0:
                    current_centroids.append(np.mean(positions[indices_final], axis=0))
            centroids_final = np.array(current_centroids)

            for c_id in range(next_new_cluster_id):
                indices_final = np.where(final_labels == c_id)[0]
                if len(indices_final) == 0: continue
                cluster_evals_final = evaluations[indices_final]
                best_idx_in_final_cluster = indices_final[np.argmin(cluster_evals_final)]
                best_positions_final.append(positions[best_idx_in_final_cluster])
                best_evaluations_final.append(evaluations[best_idx_in_final_cluster])

        print(f"   K-Means Split (final): k={final_k} clusters.")
        return final_k, final_labels, np.array(best_positions_final), np.array(best_evaluations_final), np.array(centroids_final)

    def optimize(self):
        while self.evaluations_count < self.NMaxFitEval:
            prob_matrix = self._calculate_prob_matrix()
            mutant_vectors = self._generate_all_mutants(prob_matrix)
            trial_vectors = self._vectorized_crossover(self.positions, mutant_vectors)

            trial_fitnesses = self._evaluate(trial_vectors)
            evals_done = trial_vectors.shape[0]

            if self.evaluations_count + evals_done > self.NMaxFitEval:
                evals_needed = self.NMaxFitEval - self.evaluations_count
                trial_vectors = trial_vectors[:evals_needed]
                trial_fitnesses = trial_fitnesses[:evals_needed]
                evals_done = evals_needed

            self.evaluations_count += evals_done

            if evals_done == 0:
                break

            dists_crowding = np.linalg.norm(trial_vectors[:, None, :] - self.positions[None, :, :], axis=2)
            nearest_indices = np.argmin(dists_crowding, axis=1)
            nearest_fitnesses = self.fitnesses[nearest_indices]
            is_trial_better = trial_fitnesses < nearest_fitnesses

            new_positions = self.positions.copy()
            new_fitnesses = self.fitnesses.copy()

            dest_indices = nearest_indices[is_trial_better]
            src_indices = np.where(is_trial_better)[0]

            new_positions[dest_indices] = trial_vectors[src_indices]
            new_fitnesses[dest_indices] = trial_fitnesses[src_indices]

            self.positions = new_positions
            self.fitnesses = new_fitnesses

            current_best_idx = np.argmin(self.fitnesses)

            if self.fitnesses[current_best_idx] < self.global_best_fitness:
                self.global_best_fitness = self.fitnesses[current_best_idx]
                self.global_best_position = self.positions[current_best_idx].copy()

            self.convergence_history.append((self.evaluations_count, self.global_best_fitness, self.positions))

        # --- ADAPTIVE CLUSTERING ---
        final_fitnesses = self.fitnesses
        final_positions = self.positions

        n_final_clusters = 0
        final_labels = np.full(self.NP, -1, dtype=int)
        clusters_best_positions = np.array([])
        clusters_best_fitnesses = np.array([])
        clusters_center_points = np.array([])

        if self.clustering_mode == 'normal':
            print(f"Normal Clustering: {self.NP} points")

            if len(final_positions) > 0:
                n_final_clusters, final_labels, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_silhouette(final_positions, final_fitnesses, k_max=20)
            else:
                n_final_clusters=0; final_labels=np.array([]); clusters_best_positions=np.array([]); clusters_best_fitnesses=np.array([]); clusters_center_points=np.array([])

        elif self.clustering_mode == 'elite_split':
            if len(final_fitnesses) > 0:
                min_fitness = np.min(final_fitnesses)
            else:
                min_fitness = np.inf

            elite_mask = final_fitnesses <= min_fitness + self.elite_threshold
            elite_indices = np.where(elite_mask)[0]
            non_elite_indices = np.where(~elite_mask)[0]

            elite_positions = final_positions[elite_indices]
            elite_fitnesses = final_fitnesses[elite_indices]

            print(f"Elite Split Clustering: {len(elite_indices)} elites, {len(non_elite_indices)} non-elites (thr={self.elite_threshold:.1E})")

            if len(elite_indices) > 0:
                n_elite_clusters, elite_labels_raw, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_split(elite_positions, elite_fitnesses, k_max=20, silhouette_threshold=0.4, split_threshold=self.split_threshold)

                if len(elite_labels_raw) > 0:
                    unique_elite_labels = sorted([l for l in np.unique(elite_labels_raw) if l != -1])
                    label_map = {old_label: new_label for new_label, old_label in enumerate(unique_elite_labels)}
                    elite_labels_mapped = np.array([label_map.get(l, -1) for l in elite_labels_raw])
                    final_labels[elite_indices] = elite_labels_mapped

            n_final_clusters = len(set(l for l in final_labels if l != -1))
        else:
            print(f"WARNING: Unknown clustering mode '{self.clustering_mode}'. Skipping clustering.")

        final_best_idx = np.argmin(self.fitnesses) if len(self.fitnesses) > 0 else -1

        return {
            "best_fitness": self.fitnesses[final_best_idx] if final_best_idx != -1 else np.inf,
            "best_particle": self.positions[final_best_idx] if final_best_idx != -1 else np.array([]),
            "mean_fitness": np.mean(self.fitnesses) if len(self.fitnesses)>0 else np.inf,
            "std_fitness": np.std(self.fitnesses) if len(self.fitnesses)>0 else 0,
            "last_positions": self.positions,
            "last_fitnesses": self.fitnesses,
            "clusters_best_positions": clusters_best_positions,
            "clusters_best_fitnesses": clusters_best_fitnesses,
            "n_clusters": n_final_clusters,
            "labels": final_labels,
            "clusters_center_points": clusters_center_points,
            "convergence_history": self.convergence_history,
        }

"""## FER-CDEEPSO"""

class FER_CDEEPSO:
    """
    FER-CDEEPSO: Combines FER-DE and FER-PSO
    """
    def __init__(self, objective_function, dimensions, bounds, NP, NMaxFitEval,
                 w=0.5, wA=1.5, wC=1.5, lambda_val=0.1,
                 k_mem=5, tau_mut=0.5, p_com=0.5,
                 CR=0.7, x_de_strategy='DE/rand/1',
                 xr_strategy='sg',
                 clustering_mode='normal',
                 elite_threshold=5e-1,
                 split_threshold=1e-2,
                 ls_step_size = 0.1,
                 ls_local_iterations = 10,
                 seed=None):

        if seed is not None:
            np.random.seed(seed)

        if clustering_mode not in ['elite_split', 'normal']:
             raise ValueError(f"Unknown clustering mode: {clustering_mode}. Use 'elite_split' or 'normal'.")

        self._strategy_map = {
            'DE/best/1': (self._ferde_best_1, 3),
            'DE/rand/1': (self._ferde_rand_1, 3),
            'DE/current-to-best/2': (self._ferde_current_to_best_2, 3),
            'DE/best/2': (self._ferde_best_2, 5),
            'DE/rand/2': (self._ferde_rand_2, 5)
        }

        if x_de_strategy not in self._strategy_map:
            raise ValueError(f"Unknown DE strategy: {x_de_strategy}")

        self.de_strategy_func, self.de_k_needed = self._strategy_map[x_de_strategy]

        self.xr_strategy = xr_strategy
        self.obj_fn = objective_function
        self.D = dimensions
        self.NP = NP
        self.NMaxFitEval = NMaxFitEval
        self.k_mem = k_mem
        self.p_com = p_com
        self.CR = CR
        self.tau_mut = tau_mut

        # Base (unmutated) weights. The per-iteration mutation must always be
        # applied to these, never to the previously mutated values, otherwise
        # the weights perform an unbounded random walk instead of oscillating
        # around the configured setting.
        self.w0 = w
        self.wA0 = wA
        self.wC0 = wC

        self.w = w
        self.wA = wA
        self.wC = wC

        self.clustering_mode = clustering_mode
        self.elite_threshold = elite_threshold
        self.split_threshold = split_threshold

        self.ls_step_size = ls_step_size
        self.ls_local_iterations = ls_local_iterations

        self.bounds = np.array(bounds)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.range = self.upper - self.lower
        self.v_max = lambda_val * self.range

        self.positions = np.random.uniform(self.lower, self.upper, (self.NP, self.D))
        self.velocities = np.random.uniform(-self.v_max, self.v_max, (self.NP, self.D))

        self.fitnesses = self.obj_fn(self.positions)

        self.evaluations_count = self.NP

        best_idx = np.argmin(self.fitnesses)
        self.global_best_position = self.positions[best_idx].copy()
        self.global_best_fitness = self.fitnesses[best_idx]

        self.memory_positions = self.positions.copy()
        self.memory_fitness = self.fitnesses.copy()

        self.convergence_history = [(self.evaluations_count, self.global_best_fitness, self.positions)]

    def _mutate_weights(self):
        base = np.array([self.w0, self.wA0, self.wC0])
        self.w, self.wA, self.wC = base + self.tau_mut * np.random.randn(3)

    def _generate_communication_matrix(self):
        mask = (np.random.rand(self.D) <= self.p_com).astype(float)
        return mask

    def _binomial_crossover(self, target, mutant):
        mutant_bounded = np.clip(mutant, self.bounds[:, 0], self.bounds[:, 1])
        rand_matrix = np.random.rand(self.NP, self.D)
        j_rand = np.random.randint(0, self.D, self.NP)
        mask = rand_matrix < self.CR
        mask[np.arange(self.NP), j_rand] = True
        offspring = np.where(mask, mutant_bounded, target)
        offspring = np.clip(offspring, self.bounds[:, 0], self.bounds[:, 1])
        return offspring

    def _calculate_ferpso_matrix(self):
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        distances = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(distances, np.inf)
        fit_j = self.fitnesses[None, :]
        fit_i = self.fitnesses[:, None]
        fit_diff = fit_i - fit_j

        try:
            f_max = np.max(self.fitnesses)
            f_min = np.min(self.fitnesses)
        except ValueError:
            f_max = 0
            f_min = 0

        diag_dist = np.linalg.norm(self.upper - self.lower)
        alpha = diag_dist / (f_max - f_min + 1e-12)

        with np.errstate(divide='ignore', invalid='ignore'):
            FER = alpha * fit_diff / (distances + 1e-12)

        FER = np.nan_to_num(FER, nan=0.0, posinf=0.0, neginf=0.0)
        return FER

    def _best_neighbors_by_FER(self, FER_matrix):
        if FER_matrix.shape[1] == 0:
            return np.array([], dtype=int)
        best_neighbors = np.argmax(FER_matrix, axis=1)
        return best_neighbors

    def _calculate_ferde_prob_matrix(self):
        try:
            worst_fitness = np.max(self.fitnesses)
        except ValueError:
            worst_fitness = 0.0

        dists = np.linalg.norm(self.positions[:, None, :] - self.positions[None, :, :], axis=2)

        if self.NP > 1:
            avg_dists = np.sum(dists, axis=1) / (self.NP - 1)
        else:
            avg_dists = np.zeros(1)

        fer_num = worst_fitness - self.fitnesses[None, :]
        fer_den = dists.copy()
        np.fill_diagonal(fer_den, np.inf)

        with np.errstate(divide='ignore', invalid='ignore'):
            prob_matrix = fer_num / fer_den

        prob_matrix = np.nan_to_num(prob_matrix, nan=0.0, posinf=0.0, neginf=0.0)

        if self.NP > 1:
            mask = (dists >= avg_dists[:, None])
            prob_matrix[mask] = 0.0

        prob_matrix[prob_matrix < 0] = 0.0
        row_sums = np.sum(prob_matrix, axis=1, keepdims=True); all_zero_mask = (row_sums == 0)

        if self.NP > 0:
            prob_matrix[all_zero_mask.flatten()] = 1.0 / self.NP
            row_sums[all_zero_mask] = 1.0
            safe_row_sums = np.where(row_sums == 0, 1, row_sums)
            prob_matrix = prob_matrix / safe_row_sums
        else:
            prob_matrix = np.array([[]])

        return prob_matrix

    def _select_neighbors(self, R_p, k=2):
        NP = R_p.shape[0]
        if NP == 0:
            return np.array([], dtype=int).reshape(0, k)

        cum_probs = np.cumsum(R_p, axis=1)

        if cum_probs.shape[1] > 0:
            cum_probs[:, -1] = np.maximum(cum_probs[:, -1], 1.0)

        rand_vals = np.random.rand(NP, k)
        indices = (rand_vals[..., None] > cum_probs[:, None, :]).sum(axis=2)
        indices = np.clip(indices, 0, max(0, NP - 1))
        return indices

    def _kmeans_clustering_with_silhouette(self, positions, evaluations, k_max=20, silhouette_threshold=0.45):
        n_samples = len(positions)

        if n_samples == 0:
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])

        if n_samples == 1:
            return 1, np.zeros(1, dtype=int), positions, evaluations, positions

        max_k = min(k_max, n_samples - 1)
        best_k = 1
        best_labels = np.zeros(n_samples, dtype=int)

        try:
            best_model = KMeans(n_clusters=1, n_init='auto', random_state=0).fit(positions)
        except Exception as e:
            print(f"KMeans Error (k=1): {e}. Returning k=0.")
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])

        if max_k < 2:
            print(f"⚠️ KMeans: k <= 1 (samples={n_samples}). k=1.")
        else:
            silhouette_scores = []; models = []; valid_k_found = False

            for k_test in range(2, max_k + 1):
                unique_points = len(np.unique(positions, axis=0))

                if k_test > unique_points: continue

                try:
                    kmeans = KMeans(n_clusters=k_test, n_init='auto', random_state=0)
                    labels = kmeans.fit_predict(positions)
                except Exception as e:
                    print(f"KMeans Error (k={k_test}): {e}. Skipping k.")
                    continue

                try:
                    num_labels_found = len(set(labels))

                    if num_labels_found > 1:
                        score = silhouette_score(positions, labels); valid_k_found = True
                    else:
                        score = -1.0
                except ValueError:
                    score = -1.0

                silhouette_scores.append(round(score, 4))
                models.append((k_test, kmeans, labels))

            if valid_k_found and silhouette_scores and np.max(silhouette_scores) > -1.0:
                best_idx = int(np.argmax(silhouette_scores))
                best_k_cand, best_model_cand, best_labels_cand = models[best_idx]
                best_silhouette = silhouette_scores[best_idx]

                print(f"🔹 Normal KMeans: k={best_k_cand} (Best Silhouette = {best_silhouette:.4f})")

                if best_silhouette >= silhouette_threshold:
                    best_k = best_k_cand; best_labels = best_labels_cand; best_model = best_model_cand
                else:
                    print(f"⚠️ Low Normal KMeans Silhouette ({best_silhouette:.4f} < {silhouette_threshold}). k=1.")
            else:
                print(f"⚠️ Normal KMeans: k > 1 invalid. k=1.")

        best_positions, best_evaluations = [], []

        if best_k > 0:
            valid_clusters = [cid for cid in range(best_k) if np.any(best_labels == cid)]

            for cluster_id in valid_clusters:
                indices = np.where(best_labels == cluster_id)[0]

                if len(indices) == 0: continue

                cluster_evals = evaluations[indices]
                best_idx_in_cluster = indices[np.argmin(cluster_evals)]
                best_positions.append(positions[best_idx_in_cluster])
                best_evaluations.append(evaluations[best_idx_in_cluster])

        centroids = best_model.cluster_centers_ if hasattr(best_model, 'cluster_centers_') else np.array([])

        if best_k == 1 and len(positions) > 0 and centroids.size == 0:
            centroids = np.array([np.mean(positions, axis=0)])

        return best_k, best_labels, np.array(best_positions), np.array(best_evaluations), centroids

    def _kmeans_clustering_with_split(self, positions, evaluations, k_max=20, silhouette_threshold=0.4, split_threshold=1e-2):
        n_samples = len(positions)

        if n_samples == 0:
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])

        if n_samples == 1:
            return 1, np.zeros(1, dtype=int), positions, evaluations, positions

        max_k = min(k_max, n_samples - 1)
        initial_best_k = 1; initial_best_labels = np.zeros(n_samples, dtype=int)

        try:
            initial_best_model = KMeans(n_clusters=1, n_init='auto', random_state=0).fit(positions)
        except Exception as e:
            print(f"KMeans Error (k=1) in Split: {e}. Returning k=0.")
            return 0, np.array([], dtype=int), np.array([]), np.array([]), np.array([])

        if max_k >= 2:
            silhouette_scores = []; models = []; valid_k_found = False
            for k_test in range(2, max_k + 1):
                unique_points = len(np.unique(positions, axis=0))

                if k_test > unique_points: continue

                try:
                    kmeans = KMeans(n_clusters=k_test, n_init='auto', random_state=0)
                    labels = kmeans.fit_predict(positions)
                except Exception as e:
                    print(f"KMeans Error (k={k_test}) in Split: {e}. Skipping k.")
                    continue

                try:
                    num_labels_found = len(set(labels))
                    if num_labels_found > 1:
                        score = silhouette_score(positions, labels); valid_k_found = True
                    else:
                        score = -1.0
                except ValueError:
                    score = -1.0

                silhouette_scores.append(round(score, 4)); models.append((k_test, kmeans, labels))

            if valid_k_found and silhouette_scores and np.max(silhouette_scores) > -1.0:
                best_idx = int(np.argmax(silhouette_scores))
                initial_best_k, initial_best_model, initial_best_labels = models[best_idx]
                best_silhouette = silhouette_scores[best_idx]
                print(f"🔹 K-Means Split (initial): k={initial_best_k} (Best Silhouette = {best_silhouette:.4f})")

            else: print(f"⚠️ K-Means Split (initial): k > 1 invalid. Starting with k=1.")

        final_labels = initial_best_labels.copy()
        next_new_cluster_id = initial_best_k

        for c in range(initial_best_k):
            indices_in_c = np.where(initial_best_labels == c)[0]

            if len(indices_in_c) <= 1: continue

            positions_in_c = positions[indices_in_c]

            try:
                dist_matrix_c = squareform(pdist(positions_in_c))
                adjacency_matrix = dist_matrix_c <= split_threshold
                n_components, component_labels = connected_components(csgraph=adjacency_matrix, directed=False, return_labels=True)

                if n_components > 1:
                    print(f"   Splitting KMeans cluster {c} -> {n_components} comps (thr={split_threshold:.1E})")

                    for comp_label in range(1, n_components):
                        sub_cluster_indices_in_c = np.where(component_labels == comp_label)[0]
                        orig_indices_to_relabel = indices_in_c[sub_cluster_indices_in_c]
                        final_labels[orig_indices_to_relabel] = next_new_cluster_id
                        next_new_cluster_id += 1

            except ImportError:
                print("Warning: Scipy not found, skipping cluster split step.")
                break
            except Exception as e:
                print(f"Error during cluster split {c}: {e}")

        final_k = len(set(l for l in final_labels if l != -1))
        best_positions_final, best_evaluations_final, centroids_final = [], [], []

        if final_k > 0:
            current_centroids = []

            for c_id in range(next_new_cluster_id):
                indices_final = np.where(final_labels == c_id)[0]

                if len(indices_final) > 0:
                    current_centroids.append(np.mean(positions[indices_final], axis=0))

            centroids_final = np.array(current_centroids)

            for c_id in range(next_new_cluster_id):
                indices_final = np.where(final_labels == c_id)[0]

                if len(indices_final) == 0: continue

                cluster_evals_final = evaluations[indices_final]
                best_idx_in_final_cluster = indices_final[np.argmin(cluster_evals_final)]
                best_positions_final.append(positions[best_idx_in_final_cluster])
                best_evaluations_final.append(evaluations[best_idx_in_final_cluster])

        print(f"   K-Means Split (final): k={final_k} clusters.")
        return final_k, final_labels, np.array(best_positions_final), np.array(best_evaluations_final), np.array(centroids_final)


    def _ferde_best_1(self, pop, R_p):
        r_indices = self._select_neighbors(R_p, k=3)
        X_best, X_r1, X_r2 = pop[r_indices[:, 0]], pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        F = np.random.rand(self.NP, self.D)
        return X_best + F * (X_r1 - X_r2)

    def _ferde_rand_1(self, pop, R_p):
        r_indices = self._select_neighbors(R_p, k=3)
        X_r1, X_r2, X_r3 = pop[r_indices[:, 0]], pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        F = np.random.rand(self.NP, self.D)
        return X_r1 + F * (X_r2 - X_r3)

    def _ferde_current_to_best_2(self, pop, R_p):
        r_indices = self._select_neighbors(R_p, k=3)
        X_best, X_r1, X_r2 = pop[r_indices[:, 0]], pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        F = np.random.rand(self.NP, self.D)
        return pop + F * (X_best - pop + X_r1 - X_r2)

    def _ferde_best_2(self, pop, R_p):
        r_indices = self._select_neighbors(R_p, k=5)
        X_best = pop[r_indices[:, 0]]
        X_r1, X_r2 = pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        X_r3, X_r4 = pop[r_indices[:, 3]], pop[r_indices[:, 4]]
        F1 = np.random.rand(self.NP, self.D)
        F2 = np.random.rand(self.NP, self.D)
        return X_best + F1 * (X_r1 - X_r2) + F2 * (X_r3 - X_r4)

    def _ferde_rand_2(self, pop, R_p):
        r_indices = self._select_neighbors(R_p, k=5)
        X_r1 = pop[r_indices[:, 0]]
        X_r2, X_r3 = pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        X_r4, X_r5 = pop[r_indices[:, 3]], pop[r_indices[:, 4]]
        F1 = np.random.rand(self.NP, self.D)
        F2 = np.random.rand(self.NP, self.D)
        return X_r1 + F1 * (X_r2 - X_r3) + F2 * (X_r4 - X_r5)

    def _X_de(self, R_p):
        return self.de_strategy_func(self.positions, R_p)

    def optimize(self):
        while self.evaluations_count < self.NMaxFitEval:
            # --- COGNITIVE COMPONENT (FER-DE) ---
            prob_matrix_de = self._calculate_ferde_prob_matrix()

            X_de = self._X_de(prob_matrix_de)
            U_st = self._binomial_crossover(self.positions, X_de)

            fitness_U_st = self.obj_fn(U_st)

            self.evaluations_count += self.NP

            dists_pre_de = np.linalg.norm(U_st[:, None, :] - self.positions[None, :, :], axis=2)
            nearest_idx_pre_de = np.argmin(dists_pre_de, axis=1)

            nearest_fit_pre_de = self.fitnesses[nearest_idx_pre_de]
            replace_pre_de = fitness_U_st < nearest_fit_pre_de

            dest_idx_pre_de = nearest_idx_pre_de[replace_pre_de]
            src_idx_pre_de = np.where(replace_pre_de)[0]

            X_st = self.positions.copy()
            selected_fit = self.fitnesses.copy()
            X_st[dest_idx_pre_de] = U_st[src_idx_pre_de]
            selected_fit[dest_idx_pre_de] = fitness_U_st[src_idx_pre_de]

            # --- SOCIAL COMPONENT (FER-PSO) ---
            fer_matrix_pso = self._calculate_ferpso_matrix()
            idx_best_neighbors = self._best_neighbors_by_FER(fer_matrix_pso)

            x_fer_neighbors = self.positions[idx_best_neighbors]
            x_fer_neighbors_mutated = x_fer_neighbors * (1 + self.tau_mut * np.random.randn(self.NP, self.D))
            x_fer_neighbors_mutated = np.clip(x_fer_neighbors_mutated, self.lower, self.upper)

            C = self._generate_communication_matrix()

            # --- EQUATION OF MOTION ---
            self._mutate_weights()

            cog = self.wA * (X_st - self.positions)
            soc = self.wC * ((x_fer_neighbors_mutated - self.positions) * C)

            new_v = self.w * self.velocities + cog + soc
            new_v = np.clip(new_v, -self.v_max, self.v_max)

            new_x = self.positions + new_v
            new_x = np.clip(new_x, self.lower, self.upper)

            fitness_new_x = self.obj_fn(new_x)

            self.evaluations_count += self.NP

            # --- SELECTION (Parallel Crowding) ---
            current_positions = self.positions.copy()
            current_fitnesses = self.fitnesses.copy()
            current_velocities = self.velocities.copy()

            de_next_gen_positions = current_positions.copy()
            de_next_gen_fitness = current_fitnesses.copy()

            dists_de = np.linalg.norm(X_st[:, None, :] - current_positions[None, :, :], axis=2)
            nearest_idx_de = np.argmin(dists_de, axis=1)
            nearest_fit_de = current_fitnesses[nearest_idx_de]

            replace_de = selected_fit < nearest_fit_de
            dest_idx_de = nearest_idx_de[replace_de]
            src_idx_de = np.where(replace_de)[0]

            de_next_gen_positions[dest_idx_de] = X_st[src_idx_de]
            de_next_gen_fitness[dest_idx_de] = selected_fit[src_idx_de]

            pso_next_gen_positions = current_positions.copy()
            pso_next_gen_fitness = current_fitnesses.copy()
            pso_next_gen_velocities = current_velocities.copy()

            dists_pso = np.linalg.norm(new_x[:, None, :] - current_positions[None, :, :], axis=2)
            nearest_idx_pso = np.argmin(dists_pso, axis=1)
            nearest_fit_pso = current_fitnesses[nearest_idx_pso]

            replace_pso = fitness_new_x < nearest_fit_pso
            dest_idx_pso = nearest_idx_pso[replace_pso]
            src_idx_pso = np.where(replace_pso)[0]

            pso_next_gen_positions[dest_idx_pso] = new_x[src_idx_pso]
            pso_next_gen_fitness[dest_idx_pso] = fitness_new_x[src_idx_pso]
            pso_next_gen_velocities[dest_idx_pso] = new_v[src_idx_pso]

            pso_is_better = pso_next_gen_fitness < de_next_gen_fitness

            next_gen_positions = np.where(pso_is_better[:, None], pso_next_gen_positions, de_next_gen_positions)
            next_gen_fitness = np.where(pso_is_better, pso_next_gen_fitness, de_next_gen_fitness)
            next_gen_velocities = np.where(pso_is_better[:, None], pso_next_gen_velocities, current_velocities)

            self.positions = next_gen_positions
            self.fitnesses = next_gen_fitness
            self.velocities = next_gen_velocities

            # --- COLLECTIVE MEMORY ---
            self.memory_positions = np.vstack((self.memory_positions, self.positions))
            self.memory_fitness = np.hstack((self.memory_fitness, self.fitnesses))

            if len(self.memory_fitness) > self.k_mem:
                idx = np.argsort(self.memory_fitness)[:self.k_mem]
                self.memory_positions = self.memory_positions[idx]
                self.memory_fitness = self.memory_fitness[idx]

            best_idx = np.argmin(self.memory_fitness)
            if self.memory_fitness[best_idx] < self.global_best_fitness:
                self.global_best_fitness = self.memory_fitness[best_idx]
                self.global_best_position = self.memory_positions[best_idx].copy()

            self.convergence_history.append((self.evaluations_count, self.global_best_fitness, self.positions))

        # --- CLUSTERING ---
        final_fitnesses = self.fitnesses
        final_positions = self.positions

        n_final_clusters = 0
        final_labels = np.full(self.NP, -1, dtype=int)
        clusters_best_positions = np.array([])
        clusters_best_fitnesses = np.array([])
        clusters_center_points = np.array([])

        if self.clustering_mode == 'normal':
            if len(final_positions) > 0:
                n_final_clusters, final_labels, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_silhouette(final_positions, final_fitnesses, k_max=20)
            else:
                n_final_clusters=0; final_labels=np.array([]); clusters_best_positions=np.array([]); clusters_best_fitnesses=np.array([]); clusters_center_points=np.array([])

        elif self.clustering_mode == 'elite_split':
            if len(final_fitnesses) > 0:
                min_fitness = np.min(final_fitnesses)
            else:
                min_fitness = np.inf

            elite_mask = final_fitnesses <= min_fitness + self.elite_threshold
            elite_indices = np.where(elite_mask)[0]
            non_elite_indices = np.where(~elite_mask)[0]

            elite_positions = final_positions[elite_indices]
            elite_fitnesses = final_fitnesses[elite_indices]

            if len(elite_indices) > 0:
                n_elite_clusters, elite_labels_raw, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_split(
                    elite_positions,
                    elite_fitnesses,
                    k_max=20,
                    silhouette_threshold=0.4,
                    split_threshold=self.split_threshold
                )

                if len(elite_labels_raw) > 0:
                    unique_elite_labels = sorted([l for l in np.unique(elite_labels_raw) if l != -1])
                    label_map = {old_label: new_label for new_label, old_label in enumerate(unique_elite_labels)}
                    elite_labels_mapped = np.array([label_map.get(l, -1) for l in elite_labels_raw])
                    final_labels[elite_indices] = elite_labels_mapped

            n_final_clusters = len(set(l for l in final_labels if l != -1))

        final_best_idx = np.argmin(self.fitnesses) if len(self.fitnesses) > 0 else -1

        return {
            "best_fitness": self.fitnesses[final_best_idx] if final_best_idx != -1 else np.inf,
            "best_particle": self.positions[final_best_idx] if final_best_idx != -1 else np.array([]),
            "mean_fitness": np.mean(self.fitnesses) if len(self.fitnesses)>0 else np.inf,
            "std_fitness": np.std(self.fitnesses) if len(self.fitnesses)>0 else 0,
            "last_positions": self.positions,
            "last_fitnesses": self.fitnesses,
            "clusters_best_positions": clusters_best_positions,
            "clusters_best_fitnesses": clusters_best_fitnesses,
            "n_clusters": n_final_clusters,
            "labels": final_labels,
            "clusters_center_points": clusters_center_points,
            "convergence_history": self.convergence_history,
        }

"""## CDEEPSO FER-DE"""

class CDEEPSO_FER_DE(FER_CDEEPSO):
    """
    CDEEPSO FER-DE (Inherits from FER-CDEEPSO, overrides social behavior)
    Uses Standard PSO Social Component (gbest) instead of FER-PSO.
    """
    def optimize(self):
        while self.evaluations_count < self.NMaxFitEval:
            # --- COGNITIVE COMPONENT (FER-DE) ---
            prob_matrix_de = self._calculate_ferde_prob_matrix()

            X_de = self._X_de(prob_matrix_de)
            U_st = self._binomial_crossover(self.positions, X_de)

            fitness_U_st = self.obj_fn(U_st)

            self.evaluations_count += self.NP

            dists_pre_de = np.linalg.norm(U_st[:, None, :] - self.positions[None, :, :], axis=2)
            nearest_idx_pre_de = np.argmin(dists_pre_de, axis=1)

            nearest_fit_pre_de = self.fitnesses[nearest_idx_pre_de]
            replace_pre_de = fitness_U_st < nearest_fit_pre_de

            dest_idx_pre_de = nearest_idx_pre_de[replace_pre_de]
            src_idx_pre_de = np.where(replace_pre_de)[0]

            X_st = self.positions.copy()
            selected_fit = self.fitnesses.copy()
            X_st[dest_idx_pre_de] = U_st[src_idx_pre_de]
            selected_fit[dest_idx_pre_de] = fitness_U_st[src_idx_pre_de]

            # --- SOCIAL COMPONENT (STANDARD PSO) ---
            x_gb_tilde = self.global_best_position * (1 + self.tau_mut * np.random.randn(self.D))
            x_gb_tilde = np.clip(x_gb_tilde, self.lower, self.upper)

            C = self._generate_communication_matrix()
            self._mutate_weights()

            cog = self.wA * (X_st - self.positions)
            soc = self.wC * ((x_gb_tilde - self.positions) * C)

            new_v = self.w * self.velocities + cog + soc
            new_v = np.clip(new_v, -self.v_max, self.v_max)

            new_x = self.positions + new_v
            new_x = np.clip(new_x, self.lower, self.upper)

            fitness_new_x = self.obj_fn(new_x)

            self.evaluations_count += self.NP

            # --- SELECTION ---
            final_improved = fitness_new_x < selected_fit
            self.positions = np.where(final_improved[:, None], new_x, X_st)
            self.velocities = np.where(final_improved[:, None], new_v, self.velocities)
            self.fitnesses = np.where(final_improved, fitness_new_x, selected_fit)

            # --- COLLECTIVE MEMORY ---
            self.memory_positions = np.vstack((self.memory_positions, self.positions))
            self.memory_fitness = np.hstack((self.memory_fitness, self.fitnesses))

            if len(self.memory_fitness) > self.k_mem:
                idx = np.argsort(self.memory_fitness)[:self.k_mem]
                self.memory_positions = self.memory_positions[idx]
                self.memory_fitness = self.memory_fitness[idx]

            best_idx = np.argmin(self.memory_fitness)
            if self.memory_fitness[best_idx] < self.global_best_fitness:
                self.global_best_fitness = self.memory_fitness[best_idx]
                self.global_best_position = self.memory_positions[best_idx].copy()

            self.convergence_history.append((self.evaluations_count, self.global_best_fitness, self.positions))

        # --- CLUSTERING ---
        final_fitnesses = self.fitnesses
        final_positions = self.positions

        n_final_clusters = 0
        final_labels = np.full(self.NP, -1, dtype=int)
        clusters_best_positions = np.array([])
        clusters_best_fitnesses = np.array([])
        clusters_center_points = np.array([])

        if self.clustering_mode == 'normal':
            if len(final_positions) > 0:
                n_final_clusters, final_labels, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_silhouette(final_positions, final_fitnesses, k_max=20)
            else:
                n_final_clusters=0; final_labels=np.array([]); clusters_best_positions=np.array([]); clusters_best_fitnesses=np.array([]); clusters_center_points=np.array([])

        elif self.clustering_mode == 'elite_split':
            if len(final_fitnesses) > 0:
                min_fitness = np.min(final_fitnesses)
            else:
                min_fitness = np.inf

            elite_mask = final_fitnesses <= min_fitness + self.elite_threshold
            elite_indices = np.where(elite_mask)[0]

            elite_positions = final_positions[elite_indices]
            elite_fitnesses = final_fitnesses[elite_indices]

            if len(elite_indices) > 0:
                n_elite_clusters, elite_labels_raw, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_split(
                    elite_positions,
                    elite_fitnesses,
                    k_max=20,
                    silhouette_threshold=0.4,
                    split_threshold=self.split_threshold
                )

                if len(elite_labels_raw) > 0:
                    unique_elite_labels = sorted([l for l in np.unique(elite_labels_raw) if l != -1])
                    label_map = {old_label: new_label for new_label, old_label in enumerate(unique_elite_labels)}
                    elite_labels_mapped = np.array([label_map.get(l, -1) for l in elite_labels_raw])
                    final_labels[elite_indices] = elite_labels_mapped

            n_final_clusters = len(set(l for l in final_labels if l != -1))

        final_best_idx = np.argmin(self.fitnesses) if len(self.fitnesses) > 0 else -1

        return {
            "best_fitness": self.fitnesses[final_best_idx] if final_best_idx != -1 else np.inf,
            "best_particle": self.positions[final_best_idx] if final_best_idx != -1 else np.array([]),
            "mean_fitness": np.mean(self.fitnesses) if len(self.fitnesses)>0 else np.inf,
            "std_fitness": np.std(self.fitnesses) if len(self.fitnesses)>0 else 0,
            "last_positions": self.positions,
            "last_fitnesses": self.fitnesses,
            "clusters_best_positions": clusters_best_positions,
            "clusters_best_fitnesses": clusters_best_fitnesses,
            "n_clusters": n_final_clusters,
            "labels": final_labels,
            "clusters_center_points": clusters_center_points,
            "convergence_history": self.convergence_history,
        }

"""## CDEEPSO FER-PSO"""

class CDEEPSO_FER_PSO(FER_CDEEPSO):
    """
    CDEEPSO FER-PSO: Inherits from FER-CDEEPSO, overrides to use
    Standard DE Cognitive Component paired with FER-PSO.
    """

    def _de_rand_1(self, pop):
        r_indices = np.array([np.random.choice(self.NP, size=3, replace=False) for _ in range(self.NP)])
        X_r1, X_r2, X_r3 = pop[r_indices[:, 0]], pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        beta = np.random.uniform(0.5, 1.0, size=self.NP)
        return X_r1 + beta[:, None] * (X_r2 - X_r3)

    def _de_rand_2(self, pop):
        r_indices = np.array([np.random.choice(self.NP, size=5, replace=False) for _ in range(self.NP)])
        X_r1, X_r2, X_r3 = pop[r_indices[:, 0]], pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        X_r4, X_r5 = pop[r_indices[:, 3]], pop[r_indices[:, 4]]
        beta = np.random.uniform(0.5, 1.0, size=self.NP)
        return X_r1 + beta[:, None] * (X_r2 - X_r3) + beta[:, None] * (X_r4 - X_r5)

    def _de_best_1(self, pop, global_best):
        r_indices = np.array([np.random.choice(self.NP, size=2, replace=False) for _ in range(self.NP)])
        X_r1, X_r2 = pop[r_indices[:, 0]], pop[r_indices[:, 1]]
        beta = np.random.uniform(0.5, 1.0, size=self.NP)
        return global_best + beta[:, None] * (X_r1 - X_r2)

    def _de_current_to_best_1(self, pop, global_best, X_r):
        r_indices = np.array([np.random.choice(self.NP, size=3, replace=False) for _ in range(self.NP)])
        X_r1, X_r2 = pop[r_indices[:, 0]], pop[r_indices[:, 1]]
        beta = np.random.uniform(0.5, 1.0, size=self.NP)
        return X_r + beta[:, None] * (global_best - X_r) + beta[:, None] * (X_r1 - X_r2)

    def _de_current_to_rand_1(self, pop, X_r):
        r_indices = np.array([np.random.choice(self.NP, size=3, replace=False) for _ in range(self.NP)])
        X_r1, X_r2, X_r3 = pop[r_indices[:, 0]], pop[r_indices[:, 1]], pop[r_indices[:, 2]]
        beta = np.random.uniform(0.5, 1.0, size=self.NP)
        return X_r + beta[:, None] * (X_r1 - X_r) + beta[:, None] * (X_r2 - X_r3)

    def _X_de_standard(self, global_best, X_r):
        if 'rand/1' in self.de_strategy_func.__name__:
            return self._de_rand_1(self.positions)
        elif 'rand/2' in self.de_strategy_func.__name__:
            return self._de_rand_2(self.positions)
        elif 'best/1' in self.de_strategy_func.__name__:
            return self._de_best_1(self.positions, global_best)
        elif 'current' in self.de_strategy_func.__name__:
            return self._de_current_to_best_1(self.positions, global_best, X_r)
        else:
            return self._de_rand_1(self.positions)

    def _sample_xr_sg_or_pb(self, src):
        N_src = src.shape[0]
        indices = np.random.choice(N_src, size=N_src, replace=True)
        return src[indices]

    def optimize(self):
        while self.evaluations_count < self.NMaxFitEval:
            # --- COGNITIVE COMPONENT (STANDARD DE) ---
            X_r = self._sample_xr_sg_or_pb(self.positions)
            X_de = self._X_de_standard(self.global_best_position, X_r)
            U_st = self._binomial_crossover(self.positions, X_de)

            fitness_U_st = self.obj_fn(U_st)
            self.evaluations_count += self.NP

            improved = fitness_U_st < self.fitnesses
            X_st = np.where(improved[:, None], U_st, self.positions)
            selected_fit = np.where(improved, fitness_U_st, self.fitnesses)

            # --- SOCIAL COMPONENT (FER-PSO) ---
            fer_matrix_pso = self._calculate_ferpso_matrix()
            idx_best_neighbors = self._best_neighbors_by_FER(fer_matrix_pso)

            x_fer_neighbors = self.positions[idx_best_neighbors]

            C = self._generate_communication_matrix()
            self._mutate_weights()

            cog = self.wA * (X_st - self.positions)
            soc = self.wC * ((x_fer_neighbors - self.positions) * C)

            new_v = self.w * self.velocities + cog + soc
            new_v = np.clip(new_v, -self.v_max, self.v_max)

            new_x = self.positions + new_v
            new_x = np.clip(new_x, self.lower, self.upper)

            fitness_new_x = self.obj_fn(new_x)

            self.evaluations_count += self.NP

            # --- SELECTION ---
            final_improved = fitness_new_x < selected_fit
            self.positions = np.where(final_improved[:, None], new_x, X_st)
            self.velocities = np.where(final_improved[:, None], new_v, self.velocities)
            self.fitnesses = np.where(final_improved, fitness_new_x, selected_fit)

            # --- COLLECTIVE MEMORY ---
            self.memory_positions = np.vstack((self.memory_positions, self.positions))
            self.memory_fitness = np.hstack((self.memory_fitness, self.fitnesses))

            if len(self.memory_fitness) > self.k_mem:
                idx = np.argsort(self.memory_fitness)[:self.k_mem]
                self.memory_positions = self.memory_positions[idx]
                self.memory_fitness = self.memory_fitness[idx]

            best_idx = np.argmin(self.memory_fitness)
            if self.memory_fitness[best_idx] < self.global_best_fitness:
                self.global_best_fitness = self.memory_fitness[best_idx]
                self.global_best_position = self.memory_positions[best_idx].copy()

            self.convergence_history.append((self.evaluations_count, self.global_best_fitness, self.positions))

        # --- CLUSTERING ---
        final_fitnesses = self.fitnesses
        final_positions = self.positions

        n_final_clusters = 0
        final_labels = np.full(self.NP, -1, dtype=int)
        clusters_best_positions = np.array([])
        clusters_best_fitnesses = np.array([])
        clusters_center_points = np.array([])

        if self.clustering_mode == 'normal':
            if len(final_positions) > 0:
                n_final_clusters, final_labels, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_silhouette(final_positions, final_fitnesses, k_max=20)
            else:
                n_final_clusters=0; final_labels=np.array([]); clusters_best_positions=np.array([]); clusters_best_fitnesses=np.array([]); clusters_center_points=np.array([])

        elif self.clustering_mode == 'elite_split':
            if len(final_fitnesses) > 0:
                min_fitness = np.min(final_fitnesses)
            else:
                min_fitness = np.inf

            elite_mask = final_fitnesses <= min_fitness + self.elite_threshold
            elite_indices = np.where(elite_mask)[0]

            elite_positions = final_positions[elite_indices]
            elite_fitnesses = final_fitnesses[elite_indices]

            if len(elite_indices) > 0:
                n_elite_clusters, elite_labels_raw, clusters_best_positions, clusters_best_fitnesses, clusters_center_points = self._kmeans_clustering_with_split(
                    elite_positions,
                    elite_fitnesses,
                    k_max=20,
                    silhouette_threshold=0.4,
                    split_threshold=self.split_threshold
                )

                if len(elite_labels_raw) > 0:
                    unique_elite_labels = sorted([l for l in np.unique(elite_labels_raw) if l != -1])
                    label_map = {old_label: new_label for new_label, old_label in enumerate(unique_elite_labels)}
                    elite_labels_mapped = np.array([label_map.get(l, -1) for l in elite_labels_raw])
                    final_labels[elite_indices] = elite_labels_mapped

            n_final_clusters = len(set(l for l in final_labels if l != -1))

        final_best_idx = np.argmin(self.fitnesses) if len(self.fitnesses) > 0 else -1

        return {
            "best_fitness": self.fitnesses[final_best_idx] if final_best_idx != -1 else np.inf,
            "best_particle": self.positions[final_best_idx] if final_best_idx != -1 else np.array([]),
            "mean_fitness": np.mean(self.fitnesses) if len(self.fitnesses)>0 else np.inf,
            "std_fitness": np.std(self.fitnesses) if len(self.fitnesses)>0 else 0,
            "last_positions": self.positions,
            "last_fitnesses": self.fitnesses,
            "clusters_best_positions": clusters_best_positions,
            "clusters_best_fitnesses": clusters_best_fitnesses,
            "n_clusters": n_final_clusters,
            "labels": final_labels,
            "clusters_center_points": clusters_center_points,
            "convergence_history": self.convergence_history,
        }

"""# METRICS & PLOTTING TOOLS"""

def plot_clusters(positions, best_positions, labels, title):
    if positions.shape[1] > 2:
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(positions)
    else:
        reduced = positions
        pca = None

    plt.figure(figsize=(8, 6))
    plt.title(title)
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap='tab10')
    plt.colorbar(scatter, label="Cluster")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.grid(True)

    for i in range(len(best_positions)):
        pos = best_positions[i]
        if pca is not None:
            proj = pca.transform(pos.reshape(1, -1))[0]
        else:
            proj = pos

        plt.scatter(proj[0], proj[1], c='black', s=120, edgecolors='white', marker='*',
                    label=f'Best {i}' if i == 0 else None)

    plt.legend()
    plt.show()

def plot_boxplot(results_final_fitness):
    median = np.median(results_final_fitness)

    plt.figure(figsize=(8,6))
    plt.boxplot(results_final_fitness, vert=True, patch_artist=True, showmeans=True)
    plt.text(1.1, median, f"Median = {median:.2e}")
    plt.title("CDEEPSO Best Fitness Distribution")
    plt.ylabel("Best Fitness")
    plt.grid(True)
    plt.show()

def plot_convergence(results_history, NMaxFitEval, optimum_value):
    x_common = np.linspace(0, NMaxFitEval, 100)
    all_histories_interp = []

    for hist in results_history:
        evals = [h[0] for h in hist]
        fitness = [h[1] for h in hist]
        interp = np.interp(x_common, evals, fitness)
        all_histories_interp.append(interp)

    all_histories_interp = np.array(all_histories_interp)
    mean_curve = np.mean(all_histories_interp, axis=0)

    plt.figure(figsize=(8,6))
    plt.plot(x_common, mean_curve, label="Mean", color="blue")
    plt.axhline(y=optimum_value, color="red", linestyle="--", linewidth=2, label="Theoretical Optimum")
    plt.text(x_common[0], optimum_value, f"Optimum = {optimum_value:.2e}",
             color="red", va="bottom", ha="left", fontsize=10)
    plt.title("CDEEPSO Mean Convergence Curve")
    plt.xlabel("Fitness Evaluations")
    plt.ylabel("Best Global Fitness")
    plt.legend()
    plt.grid(True)
    plt.show()

class ComputeMetrics:
    def __init__(self,
                 results,
                 result_points,
                 centroids,
                 num_runs,
                 real_optima_points,
                 number_of_real_optima,
                 optimum_value,
                 epsilon=1e-5,
                 convergence_histories=None,
                 execution_times=None) -> None:

        self.results = results
        self.result_points = result_points
        self.centroids = centroids
        self.num_runs = num_runs
        self.real_optima_points = real_optima_points
        self.number_of_real_optima = number_of_real_optima
        self.optimum_value = optimum_value
        self.epsilon = epsilon

        self.SR = 0
        self.mean_optima = 0
        self.mean_minimum_values = 0
        self.std_minimum_values = 0
        self.mean_distances = 0

        self.number_of_peaks_using_x = []
        self.number_of_peaks_using_fitness = []

        self.convergence_histories = convergence_histories
        self.mean_evaluations_until_success = 0
        self.execution_times = None if execution_times is None else np.asarray(execution_times, dtype=float)
        self.mean_execution_time = np.nan

    def calculate_success_rate(self):
        success = 0
        number_of_peaks = []

        for point in self.result_points:
            point = np.array(point)
            real_optima_points = np.array(self.real_optima_points)

            dist = np.linalg.norm(
                point[:, None, :] - real_optima_points[None, :, :],
                axis=2
            )

            found_peaks = np.sum(np.any(dist <= self.epsilon, axis=0))
            number_of_peaks.append(found_peaks)

            if found_peaks >= self.number_of_real_optima:
                success += 1

        return success / self.num_runs, number_of_peaks

    def calculate_mean_optima_found(self, number_of_peaks):
        return np.mean(number_of_peaks)

    def calculate_mean_minimum_values_found(self):
        run_distances = []
        minima_values = []
        number_of_peaks = []

        for fitness, points, cents in zip(self.results, self.result_points, self.centroids):
            found = np.abs(fitness - self.optimum_value) <= self.epsilon
            num_optima = np.sum(found)
            minima_values.extend(fitness[found])
            number_of_peaks.append(num_optima)

            found_points = points[found]
            found_centers = cents[found]

            if len(found_points) > 0:
                dists = np.linalg.norm(found_points - found_centers, axis=1)
                run_distances.append(np.mean(dists))

        return minima_values, number_of_peaks, run_distances

    def calculate_std_minimum_values_found(self, minima_values):
        return np.std(minima_values)

    def calculate_mean_distance_optima_centroids(self, distances):
        return np.mean(distances)

    def evaluations_until_success(self):
        if not self.convergence_histories:
            return np.nan

        real_optima = np.asarray(self.real_optima_points)
        times = []

        for hist in self.convergence_histories:
            t_success = np.nan

            for entry in hist:
                eval_count = entry[0]
                positions = np.asarray(entry[2])

                dist = np.linalg.norm(positions[:, None, :] - real_optima[None, :, :], axis=2)
                found_peaks = int(np.sum(np.any(dist <= self.epsilon, axis=0)))

                if found_peaks >= self.number_of_real_optima:
                    t_success = float(eval_count)
                    break

            times.append(t_success)

        times_arr = np.array(times, dtype=float)
        mask_ok = ~np.isnan(times_arr)

        return float(np.mean(times_arr[mask_ok])) if np.any(mask_ok) else 0

    def calculate_mean_execution_time(self):
        if self.execution_times is None or len(self.execution_times) == 0:
            return np.nan
        return float(np.mean(self.execution_times))

    def compute_metrics(self):
        self.SR, self.number_of_peaks_using_x = self.calculate_success_rate()
        self.mean_optima = self.calculate_mean_optima_found(self.number_of_peaks_using_x)
        minima_values, self.number_of_peaks_using_fitness, run_distances = self.calculate_mean_minimum_values_found()
        self.mean_minimum_values = np.mean(minima_values) if minima_values else np.inf
        self.std_minimum_values = self.calculate_std_minimum_values_found(minima_values) if minima_values else 0
        self.mean_distances = self.calculate_mean_distance_optima_centroids(run_distances) if run_distances else np.inf
        self.mean_evaluations_until_success = self.evaluations_until_success()
        self.mean_execution_time = self.calculate_mean_execution_time()

        return {
            "Success Rate (SR) [%]": self.SR * 100,
            "Mean Optima Found": self.mean_optima,
            "Mean Values of Minima Found": self.mean_minimum_values,
            "Standard Deviation of Minima Found": self.std_minimum_values,
            "Mean Distance from Optima to Centroids": self.mean_distances,
            "Mean Evaluations for all minima": self.mean_evaluations_until_success,
            "Mean Execution Time": self.mean_execution_time,
        }

"""# EXPERIMENT RUNNERS"""

def run_experiments(objective_fn,
                    bounds,
                    NP,
                    runs=31,
                    D=2,
                    NMaxFitEval=200000,
                    clustering_method='K-MEANS',
                    clustering_mode='normal',
                    algorithm=FER_CDEEPSO,
                    show_clusters=True):

    results_final_fitness = []
    results_history = []
    results_best_solutions = []
    results_best_fitness_each_run = []
    results_clusters_centers = []
    execution_times = []

    for i in range(runs):
        print(f"Run {i + 1} of {algorithm.__name__}")
        optimizer = algorithm(
            objective_function=objective_fn,
            dimensions=D,
            bounds=bounds,
            NP=NP,
            NMaxFitEval=NMaxFitEval,
            w=0.77,
            wA=1.6,
            wC=1.75,
            lambda_val=0.09,
            k_mem=10,
            tau_mut=0.1,
            p_com=0.7,
            CR=0.53,
            clustering_mode=clustering_mode,
            seed=(i+1)
        )

        t0 = time.perf_counter()
        output = optimizer.optimize()
        t1 = time.perf_counter()
        execution_times.append(t1 - t0)

        last_positions = output['last_positions']
        clusters_best_positions = output["clusters_best_positions"]
        labels = output['labels']

        if show_clusters:
            plot_title = "K-Means"
            plot_clusters(last_positions, clusters_best_positions, labels, plot_title)

        results_final_fitness.append(output["clusters_best_fitnesses"])
        results_history.append(output["convergence_history"])
        results_best_solutions.append(output["clusters_best_positions"])
        results_best_fitness_each_run.append(output["best_fitness"])
        results_clusters_centers.append(output["clusters_center_points"])

    return results_final_fitness, results_history, results_best_solutions, results_clusters_centers, np.array(results_best_fitness_each_run), np.array(execution_times)

def run_experiments_DE(objective_fn,
                       bounds,
                       NP,
                       runs=31,
                       D=2,
                       NMaxFitEval=200000,
                       clustering_method='K-MEANS',
                       clustering_mode='normal',
                       algorithm=FER_DE,
                       show_clusters=True):

    results_final_fitness = []
    results_history = []
    results_best_solutions = []
    results_best_fitness_each_run = []
    results_clusters_centers = []
    execution_times = []

    for i in range(runs):
        print(f"Run {i + 1} of {algorithm.__name__}")
        optimizer = algorithm(
            objective_function=objective_fn,
            dimensions=D,
            bounds=bounds,
            NP=NP,
            NMaxFitEval=NMaxFitEval,
            CR=0.1,
            de_strategy='DE/rand/1',
            clustering_mode=clustering_mode,
            seed=(i+1)
        )

        t0 = time.perf_counter()
        output = optimizer.optimize()
        t1 = time.perf_counter()
        execution_times.append(t1 - t0)

        positions_to_plot = output['last_positions']
        labels = output['labels']
        clusters_best_positions = output["clusters_best_positions"]

        if show_clusters:
            plot_title = "K-Means (on Final Population)"
            plot_clusters(positions_to_plot, clusters_best_positions, labels, plot_title)

        results_final_fitness.append(output["clusters_best_fitnesses"])
        results_history.append(output["convergence_history"])
        results_best_solutions.append(output["clusters_best_positions"])
        results_best_fitness_each_run.append(output["best_fitness"])
        results_clusters_centers.append(output["clusters_center_points"])

    return results_final_fitness, results_history, results_best_solutions, results_clusters_centers, np.array(results_best_fitness_each_run), np.array(execution_times)

"""# EXECUTING COLLECTIVE EXPERIMENTS"""

FUNCTIONS_CONFIG = {
    "rastrigin": {
        "function": rastrigin_nd,
        "bounds": [-5.12, 5.12],
        "optimum_value": 0,
        "optima_count": 1,
        "optima_points": np.array([[0, 0]]),
        "epsilon": 1e-8,
        "D": 2,
    },
    "himmelblau": {
        "function": himmelblau,
        "bounds": [-5.12, 5.12],
        "optimum_value": 0,
        "optima_count": 4,
        "optima_points": np.array([
            [ 3.0,        2.0      ],
            [-2.805118,   3.131312],
            [-3.779310,  -3.283186],
            [ 3.584428,  -1.848126]
        ]),
        "epsilon": 1e-5,
        "D": 2,
    },
    "styblinski": {
        "function": styblinski_tang_nd,
        "bounds": [-5, 5],
        "optimum_value": -39.16599 * 2,
        "optima_count": 1,
        "optima_points": np.array([[-2.903534, -2.903534]]),
        "epsilon": 1e-5,
        "D": 2
    },
    "six_hump": {
        "function": six_hump_camel,
        "bounds": [-2, 2],
        "optimum_value": -1.0316,
        "optima_count": 2,
        "optima_points": np.array([
            [ 0.0898, -0.7126],
            [-0.0898, 0.7126]
        ]),
        "epsilon": 1e-4,
        "D": 2,
    },
    "shubert": {
        "function": shubert,
        "bounds": [-10, 10],
        "optimum_value": -186.7309,
        "optima_count": 18,
        "optima_points": np.array([
            [ -7.7,  -7.1], [ -7.1,  -7.7], [ -7.7,  -0.8], [ -7.1 ,  -1.4],
            [ -7.7,  5.5],  [ -7.1,  4.9],  [ -1.4,  5.5],  [ -0.8,  4.9],
            [ -1.4,  -0.8], [ -0.8,  -1.4], [ -1.4,  -7.1], [ -0.8,  -7.7],
            [ 4.9,  5.5],   [ 5.5,  4.9],   [ 4.9,  -0.8],  [ 5.5,  -1.4],
            [ 4.9,  -7.1],  [ 5.5,  -7.7],
        ]),
        "epsilon": 5e-2,
        "D": 2,
    },
    "branin": {
        "function": branin,
        "bounds": [-5, 15],
        "optimum_value": 0.397887,
        "optima_count": 3,
        "optima_points": np.array([
            [-np.pi,   12.275],
            [ np.pi,    2.275],
            [ 9.42478,  2.475]
        ]),
        "epsilon": 1e-4,
        "D": 2,
    },
    "holder": {
        "function": holder_table,
        "bounds": [-10, 10],
        "optimum_value": -19.208502,
        "optima_count": 4,
        "optima_points": np.array([
            [ 8.05502,  9.66459], [ 8.05502, -9.66459],
            [-8.05502,  9.66459], [-8.05502, -9.66459]
        ]),
        "epsilon": 1e-2,
        "D": 2,
    },
    "hartmann6": {
        "function": hartmann6,
        "bounds": [0, 1],
        "optimum_value": -3.32237,
        "optima_count": 1,
        "optima_points": np.array([
            [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]
        ]),
        "epsilon": 1e-5,
        "D": 6,
    },
}

def run_all_cdeepso_versions(name):
    RUNS = 31
    D = FUNCTIONS_CONFIG[name]["D"]
    NMaxFitEval = 200000
    bounds = np.tile(np.array([FUNCTIONS_CONFIG[name]["bounds"]]), (D, 1))
    optimum_value = FUNCTIONS_CONFIG[name]["optimum_value"]

    population_sizes = [50, 100, 150, 200, 250, 300]

    versions = {
        "FER-CDEEPSO": FER_CDEEPSO,
        "CDEEPSO FER-DE": CDEEPSO_FER_DE,
        "CDEEPSO FER-PSO": CDEEPSO_FER_PSO,
        "FER DE ORIGINAL": FER_DE,
    }

    all_results = []

    for version_name, version_func in versions.items():
        for NP in population_sizes:
            print(f"\n=== Running {version_name} with NP={NP} ===")

            executor = run_experiments_DE if version_name == "FER DE ORIGINAL" else run_experiments
            clustering_mode = 'elite_split' if name == "shubert" else 'normal'

            results_final_fitness, results_history, results_best_solutions, clusters_center_points, results_best_fitness_each_run, execution_times = executor(
                objective_fn=FUNCTIONS_CONFIG[name]["function"],
                bounds=bounds,
                NP=NP,
                runs=RUNS,
                D=D,
                NMaxFitEval=NMaxFitEval,
                clustering_method='K-MEANS',
                clustering_mode=clustering_mode,
                algorithm=version_func,
                show_clusters=False
            )

            metrics = ComputeMetrics(
                results_final_fitness,
                results_best_solutions,
                clusters_center_points,
                RUNS,
                FUNCTIONS_CONFIG[name]["optima_points"],
                FUNCTIONS_CONFIG[name]["optima_count"],
                optimum_value,
                epsilon=FUNCTIONS_CONFIG[name]["epsilon"],
                convergence_histories=results_history,
                execution_times=execution_times
            ).compute_metrics()

            all_results.append({
                "version": version_name,
                "NP": NP,
                "RUNS": RUNS,
                "D": D,
                "NMaxFitEval": NMaxFitEval,
                "bounds": bounds,
                "optimum_value": optimum_value,
                "results_final_fitness": results_final_fitness,
                "results_history": results_history,
                "results_best_solutions": results_best_solutions,
                "clusters_center_points": clusters_center_points,
                "results_best_fitness_each_run": results_best_fitness_each_run,
                **metrics
            })

    return pd.DataFrame(all_results)

"""# RUN ALL EXPERIMENTS"""

# =============================================================================
# BATCH EXECUTION & SAVING (PICKLE)
# =============================================================================

# List of all benchmark functions defined in your setup
all_functions = [
    "rastrigin", "himmelblau", "six_hump",
    "shubert", "branin", "holder", "hartmann6"
]

print("==================================================")
print("      STARTING BATCH EXPERIMENTS EXECUTION        ")
print("==================================================")

for func_name in all_functions:
    print(f"\n[{time.strftime('%H:%M:%S')}] Starting experiments for: {func_name.upper()}")

    output_file = f"cdeepso_results_{func_name}.pkl"

    # Checkpoint system: skip if file already exists to allow pause/resume
    if os.path.exists(output_file):
        print(f"✅ Results for {func_name} already exist ({output_file}). Skipping...")
        continue

    try:
        # Run the experiments for the current function
        df_results = run_all_cdeepso_versions(func_name)

        # Save directly to a pickle file
        df_results.to_pickle(output_file)
        print(f"💾 Successfully saved results for {func_name} to {output_file}.")
    except Exception as e:
        print(f"❌ Error running {func_name}: {e}")

print("\n==================================================")
print("        ALL EXPERIMENTS CONCLUDED SUCCESSFULLY!   ")
print("==================================================")

"""# STATISTICAL TESTS"""

# =============================================================================
# STATISTICAL TESTS (READING FROM .PKL FILES)
# =============================================================================
import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp

# 1. Official benchmark functions evaluated in the thesis
OFFICIAL_FUNCTIONS = [
    "rastrigin", "himmelblau", "six_hump",
    "shubert", "branin", "holder", "hartmann6"
]

# -----------------------------------------------------------------------------
# Data Loading (Reading .pkl files from the directory)
# -----------------------------------------------------------------------------
def load_all_pickles():
    """Reads all .pkl files from the current directory and combines them into a DataFrame."""
    dfs = []
    for func in OFFICIAL_FUNCTIONS:
        file_name = f"cdeepso_results_{func}.pkl"
        if os.path.exists(file_name):
            df_func = pd.read_pickle(file_name)
            df_func["Function"] = func  # Adds a column with the function name
            dfs.append(df_func)
        else:
            print(f"⚠️ Warning: File '{file_name}' not found in the directory.")

    if not dfs:
        raise FileNotFoundError("No .pkl files found. Please run the experiments first.")

    return pd.concat(dfs, ignore_index=True)

# -----------------------------------------------------------------------------
# Metric Extractors (31 samples per algorithm)
# -----------------------------------------------------------------------------

def extract_peaks_found(df_func, alg, target_np, func_name):
    """Extracts the number of global optima found in each of the 31 runs."""
    subset = df_func[(df_func["version"] == alg) & (df_func["NP"] == target_np)]
    if subset.empty: return []

    best_solutions_per_run = subset["results_best_solutions"].values[0]
    optima_points = np.array(FUNCTIONS_CONFIG[func_name]["optima_points"])
    epsilon = FUNCTIONS_CONFIG[func_name]["epsilon"]

    peaks_per_run = []
    for run_solutions in best_solutions_per_run:
        run_solutions = np.array(run_solutions)
        if len(run_solutions) == 0:
            peaks_per_run.append(0)
            continue

        # Calculate distance between found solutions and real optima
        dist = np.linalg.norm(run_solutions[:, None, :] - optima_points[None, :, :], axis=2)

        # Count real peaks that have at least one found solution within the epsilon radius
        peaks_found = np.sum(np.any(dist <= epsilon, axis=0))
        peaks_per_run.append(peaks_found)

    return peaks_per_run

def extract_evaluations(df_func, alg, target_np, func_name):
    """Extracts the number of evaluations needed to find all optima in each run."""
    subset = df_func[(df_func["version"] == alg) & (df_func["NP"] == target_np)]
    if subset.empty: return []

    histories = subset["results_history"].values[0]
    optima_points = np.array(FUNCTIONS_CONFIG[func_name]["optima_points"])
    epsilon = FUNCTIONS_CONFIG[func_name]["epsilon"]
    target_peaks = FUNCTIONS_CONFIG[func_name]["optima_count"]
    n_max_evals = subset["NMaxFitEval"].values[0]

    evals_per_run = []
    for hist in histories:
        t_success = float(n_max_evals) # Default to max evaluations if not all are found
        for entry in hist:
            eval_count = entry[0]
            positions = np.asarray(entry[2])

            dist = np.linalg.norm(positions[:, None, :] - optima_points[None, :, :], axis=2)
            peaks_found = int(np.sum(np.any(dist <= epsilon, axis=0)))

            if peaks_found >= target_peaks:
                t_success = float(eval_count)
                break
        evals_per_run.append(t_success)

    return evals_per_run

def extract_distances(df_func, alg, target_np, func_name):
    """Extracts the mean distance from the found optima to their cluster centroids."""
    subset = df_func[(df_func["version"] == alg) & (df_func["NP"] == target_np)]
    if subset.empty: return []

    best_solutions_per_run = subset["results_best_solutions"].values[0]
    centroids_per_run = subset["clusters_center_points"].values[0]
    epsilon = FUNCTIONS_CONFIG[func_name]["epsilon"]

    distances_per_run = []
    for pts, cents in zip(best_solutions_per_run, centroids_per_run):
        pts = np.array(pts)
        cts = np.array(cents)
        if len(pts) > 0 and len(cts) > 0:
            dists = np.linalg.norm(pts - cts, axis=1)
            mean_dist = np.mean(dists)
        else:
            mean_dist = epsilon * 10 # Penalty if no optima was found
        distances_per_run.append(mean_dist)

    return distances_per_run

# -----------------------------------------------------------------------------
# Statistical Engine (Friedman + Nemenyi)
# -----------------------------------------------------------------------------

def run_metric_analysis(df, metric_name, extractor_fn, target_np=50, control_alg="FER-CDEEPSO"):
    algorithms = ["FER-CDEEPSO", "CDEEPSO FER-DE", "CDEEPSO FER-PSO", "FER DE ORIGINAL"]

    # Filter only functions that were actually loaded into the DataFrame
    available_functions = [f for f in OFFICIAL_FUNCTIONS if f in df["Function"].unique()]
    results_table = pd.DataFrame(index=available_functions, columns=algorithms)

    print(f"\n" + "="*80)
    print(f" STATISTICAL ANALYSIS | METRIC: {metric_name.upper()} | NP = {target_np}")
    print("="*80)

    for func in available_functions:
        df_func = df[df["Function"] == func]
        data_dict = {}

        for alg in algorithms:
            extracted_data = extractor_fn(df_func, alg, target_np, func)
            if len(extracted_data) > 0:
                data_dict[alg] = extracted_data

        if len(data_dict) < len(algorithms):
            print(f"⚠️  Incomplete data for {func}. Skipping...")
            continue

        df_stats = pd.DataFrame(data_dict)

        # Check for zero variance (e.g., all algorithms found 100% of the peaks in all runs)
        all_variance_zero = all(df_stats[col].var() == 0 for col in algorithms)
        all_means_equal = len(set(df_stats.mean())) == 1

        if all_variance_zero and all_means_equal:
            posthoc = pd.DataFrame(1.0, index=algorithms, columns=algorithms)
        else:
            stat, p_value = friedmanchisquare(*[df_stats[alg] for alg in algorithms])
            if p_value < 0.05:
                posthoc = sp.posthoc_nemenyi_friedman(df_stats)
            else:
                posthoc = pd.DataFrame(1.0, index=algorithms, columns=algorithms)

        row_data = {}
        for alg in algorithms:
            if alg == control_alg:
                row_data[alg] = "N.A." # Thesis nomenclature for the baseline
            else:
                p_val = posthoc.loc[control_alg, alg]
                # 1 = Statistically Different/Inferior, 0 = Statistically Equivalent
                row_data[alg] = 1 if p_val < 0.05 else 0

        results_table.loc[func] = row_data

    print(f"\nResults for '{metric_name}' (Baseline: {control_alg})")
    print("Legend: [1] Statistically significant difference | [0] Statistically equivalent")
    print("-" * 80)
    print(results_table)

    return results_table

# -----------------------------------------------------------------------------
# --- EXECUTION ---
# -----------------------------------------------------------------------------

# 1. Load all data from available .pkl files
print("Loading .pkl files from the directory...")
df_all_results = load_all_pickles()
print(f"Data successfully loaded! ({len(df_all_results)} rows processed)")

# 2. Dictionary mapping metrics to their extractors
metrics_to_test = {
    "Global Optima Found": extract_peaks_found,
    "Minimum Evaluations (Cost)": extract_evaluations,
    "Optima-Centroid Distance": extract_distances
}

# 3. Evaluated populations and control algorithm
population_sizes = [50, 100, 150, 200, 250, 300]
control_algorithm = "FER-CDEEPSO"

# 4. Test loop
statistical_tables = {}

for np_val in population_sizes:
    for metric_name, extractor in metrics_to_test.items():

        table = run_metric_analysis(
            df=df_all_results,
            metric_name=metric_name,
            extractor_fn=extractor,
            target_np=np_val,
            control_alg=control_algorithm
        )

        dict_key = f"{metric_name.replace(' ', '_')}_NP{np_val}"
        statistical_tables[dict_key] = table

        # (Optional) Automatically save tables to CSV
        # file_name = f"statistical_table_{dict_key}.csv"
        # table.to_csv(file_name)