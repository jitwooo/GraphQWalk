import json
import numpy as np
import networkx as nx
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from collections import Counter

from model.graphQwalk import QW, GraphQWalk
from model.lib import adjacency_matrix
from utils.load_graph import load_undirected_graph
from utils.rw_dir import result_path, get_maxsim_label_path

def intrinsic_evaluation(S, embeddings, metric='cosine'):
    n_nodes = S.shape[0]

    if metric == 'cosine':
        embedding_similarities = cosine_similarity(embeddings)
    elif metric == 'euclidean':
        embedding_distances = euclidean_distances(embeddings)
        embedding_similarities = 1 / (1 + embedding_distances)
    else:
        raise ValueError("Metric must be either 'cosine' or 'euclidean'")

    tau_scores = []

    for i in range(n_nodes):
        other_nodes = [j for j in range(n_nodes) if i != j]

        emb_sim_scores = embedding_similarities[i, other_nodes]

        struct_sim_scores = S[i, other_nodes]

        tau, p_value = kendalltau(emb_sim_scores, struct_sim_scores)

        if not np.isnan(tau):
            tau_scores.append(tau)

    if not tau_scores:
        return 0.0, []

    return tau_scores



def concor(G):
    A = adjacency_matrix(G)
    A = np.array(A, dtype=float)

    S = np.corrcoef(A)
    S = np.nan_to_num(S, nan=0.0)

    np.fill_diagonal(S, 1)

    return S



def maxsim(G):
    A = adjacency_matrix(G)
    num_nodes = A.shape[0]

    path_lengths_gen = nx.all_pairs_shortest_path_length(G)

    D = np.full((num_nodes, num_nodes), np.inf)
    np.fill_diagonal(D, 0)

    for source, paths in path_lengths_gen:
        for target, length in paths.items():
            D[source, target] = length

    finite_distances = D[np.isfinite(D)]
    if len(finite_distances) == 0:
        max_dist = 0
    else:
        max_dist = np.max(finite_distances)

    D[np.isinf(D)] = max_dist + 1

    fingerprints = []
    for i in range(num_nodes):
        sorted_distances = np.sort(D[i, :])
        fingerprints.append(sorted_distances)


    dissimilarity_matrix = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(i, num_nodes):
            dist = np.linalg.norm(fingerprints[i] - fingerprints[j])
            dissimilarity_matrix[i, j] = dist
            dissimilarity_matrix[j, i] = dist  # 矩阵是对称的


    max_dissimilarity = np.max(dissimilarity_matrix)

    if max_dissimilarity > 0:
        S = 1 - (dissimilarity_matrix / max_dissimilarity)
    else:
        S = np.ones((num_nodes, num_nodes))

    return S


def catrege(G):
    A = adjacency_matrix(G)
    num_nodes = A.shape[0]

    partitions = np.zeros(num_nodes, dtype=int)

    S = np.zeros((num_nodes, num_nodes), dtype=int)
    iteration = 0
    while True:
        iteration += 1
        has_changed = False
        old_partitions = partitions.copy()

        next_partition_keys = []
        for i in range(num_nodes):

            neighbors = np.where(A[i, :] > 0)[0]

            neighbor_labels = old_partitions[neighbors]

            neighbor_signature = tuple(sorted(neighbor_labels))

            node_key = (old_partitions[i], neighbor_signature)
            next_partition_keys.append(node_key)

        unique_keys = sorted(list(set(next_partition_keys)))

        key_to_label_map = {key: i for i, key in enumerate(unique_keys)}

        partitions = np.array([key_to_label_map[key] for key in next_partition_keys])

        if not np.array_equal(partitions, old_partitions):
            has_changed = True
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    if old_partitions[i] == old_partitions[j] and \
                            partitions[i] != partitions[j] and \
                            S[i, j] == 0:
                        S[i, j] = S[j, i] = iteration

        if not has_changed:
            break

    T = iteration - 1

    max_similarity = T + 1
    for i in range(num_nodes):
        for j in range(i, num_nodes):
            if i == j:
                S[i, j] = max_similarity
            elif S[i, j] == 0:
                S[i, j] = S[j, i] = max_similarity

    return S
