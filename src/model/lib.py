import numpy as np
import networkx as nx
import torch
from scipy.sparse.linalg import eigs, eigsh, lobpcg

from model.mygraph import Graph
from utils import rw_dir
import pickle
import os


def adjacency_matrix(G: nx.Graph):
    """Utility function to extract the adjacency matrix of a networkx graph"""
    return nx.adjacency_matrix(G, nodelist=sorted(G.nodes)).todense()
    # return nx.adjacency_matrix(G).todense()


def degree_matrix(G: nx.Graph):
    """Returns a degree matrix of a weighted or unweighted adjacency matrix"""
    # return np.diag(np.sum(A, axis=1))
    return np.diag([G.degree[i] for i in sorted(G.nodes)])


def laplacian(G: nx.Graph):
    A = adjacency_matrix(G)
    D = degree_matrix(G)
    return D - A


def compute_laplacian_eigh(g: Graph, k=15000):
    cache_file = rw_dir.get_cached_eigh_file_laplacian(g.graph_tag)
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
            return cache_data['eigenvalues'], cache_data['eigenvectors']

    print('calculating eigen caches...')

    if g.is_large_graph:
        L = laplacian(g)
        k = min(len(g), k)
        X = np.random.rand(L.shape[0], k)
        eigenvalues, eigenvectors = lobpcg(L, X, largest=False, tol=1e-4)
    else:
        L = laplacian(g)
        eigenvalues, eigenvectors = np.linalg.eigh(L)

    with open(cache_file, 'wb') as f:
        print('writing eigen caches...')
        eigh_dic = {'eigenvalues': eigenvalues, 'eigenvectors': eigenvectors}
        pickle.dump(eigh_dic, f)

    return eigenvalues, eigenvectors


def sinc_torch(x):
    # torch.sinc(x) = sin(x)/ (x)
    return torch.sinc(x / np.pi)


def log_gauss_diffusion_torch(E, x, sigma):
    x = torch.clamp(x, min=1e-6)
    return torch.exp(-torch.pow((E - torch.log(x)), 2) / (2 * sigma * sigma))


def qw_compute(eigenvalues, eigenvectors, E_seq_len, sigma, T, device='cpu'):
    eigenvalues = torch.tensor(eigenvalues, dtype=torch.float64, device=device)
    eigenvectors = torch.tensor(eigenvectors, dtype=torch.float64, device=device)

    N, k = eigenvectors.shape

    log_eigenvalue = eigenvalues.clone()
    log_eigenvalue[torch.abs(log_eigenvalue) <= 1e-4] = 1e-4
    log_eigenvalue = torch.log(log_eigenvalue)

    E_seq = torch.linspace(log_eigenvalue[1],
                           log_eigenvalue[-1],
                           E_seq_len,
                           device=device)

    embeddings = torch.zeros((N, E_seq_len), dtype=torch.float64, device=device)

    lambda_i = eigenvalues.view(k, 1)  # [k, 1]
    lambda_j = eigenvalues.view(1, k)  # [1, k]

    sinc_part = sinc_torch(T * (lambda_j - lambda_i))

    eigenvec_sq = eigenvectors ** 2  # [N, N] -> [k, k]

    for E_idx, E in enumerate(E_seq):
        f_E_1 = log_gauss_diffusion_torch(E, lambda_i, sigma)  # [N, 1] -> [k, 1]
        f_E_2 = log_gauss_diffusion_torch(E, lambda_j, sigma)  # [1, N] -> [1, k]

        joint_term = sinc_part * f_E_1 * f_E_2  # [N, N] -> [k, k]

        embeddings[:, E_idx] = torch.einsum('ij,ui,uj->u', joint_term, eigenvec_sq, eigenvec_sq)

        f_E_total = torch.sum(f_E_1 * f_E_2)  # [N,1] * [1,N] -> [N,N] ----> [k, k]

        f_E_total = f_E_total if torch.abs(f_E_total) > 1e-9 else 1e-9
        embeddings[:, E_idx] /= f_E_total

    return embeddings.cpu().numpy()


def compute_shortest_path_adjacency(graph, max_hop, device):
    num_nodes = len(graph)
    shortest_path_lengths_mapping = dict(nx.all_pairs_shortest_path_length(graph, cutoff=max_hop))

    rows, cols, hops = [], [], []
    for source_idx, targets in shortest_path_lengths_mapping.items():
        for target_idx, dist in targets.items():

            if dist > 0:
                rows.append(source_idx)
                cols.append(target_idx)
                hops.append(int(dist))

    rows = torch.tensor(rows, device=device, dtype=torch.long)
    cols = torch.tensor(cols, device=device, dtype=torch.long)
    hops = torch.tensor(hops, device=device, dtype=torch.long)

    sparse_mats = {}
    for hop_val in range(1, max_hop + 1):
        mask = (hops == hop_val)

        hop_rows = rows[mask]
        hop_cols = cols[mask]

        indices = torch.stack([hop_rows, hop_cols])
        values = torch.ones(indices.shape[1], device=device)

        sparse_mats[hop_val] = torch.sparse_coo_tensor(
            indices, values, (num_nodes, num_nodes)
        )

    return sparse_mats


def compute_graphQwalk_torch(graph, node_embeddings, max_hop, device='cpu'):
    embeddings_tensor = torch.from_numpy(node_embeddings).float().to(device)

    hop_mats = compute_shortest_path_adjacency(graph, max_hop, device)
    aggregated = torch.zeros_like(embeddings_tensor)

    for hop in range(1, max_hop + 1):
        v = torch.sparse.mm(hop_mats[hop], embeddings_tensor)
        aggregated += v

    aggregated += embeddings_tensor

    return aggregated.cpu().numpy()


def qw_compute_loop_only(sinc_part, eigenvec_sq, lambda_i, lambda_j, E_seq_chunk, sigma, device):
    N, k = eigenvec_sq.shape
    E_seq_len = len(E_seq_chunk)
    E_seq = E_seq_chunk

    embeddings = torch.zeros((N, E_seq_len), dtype=torch.float64, device=device)

    batch_size = 12000

    for E_idx, E in enumerate(E_seq):
        f_E_1 = log_gauss_diffusion_torch(E, lambda_i, sigma)
        f_E_2 = log_gauss_diffusion_torch(E, lambda_j, sigma)

        for u_start in range(0, N, batch_size):
            u_end = min(u_start + batch_size, N)

            eigenvec_sq_chunk = eigenvec_sq[u_start:u_end, :]

            weighted_eigenvec = eigenvec_sq_chunk * f_E_1.T

            V_J_chunk_unweighted = torch.matmul(weighted_eigenvec, sinc_part)

            V_J_chunk = V_J_chunk_unweighted * f_E_2

            VJ_V_chunk = V_J_chunk * eigenvec_sq_chunk

            embeddings[u_start:u_end, E_idx] = torch.sum(VJ_V_chunk, dim=1)

            del weighted_eigenvec, V_J_chunk_unweighted, V_J_chunk, VJ_V_chunk

        f_E_total = torch.sum(f_E_1 * f_E_2)
        f_E_total = f_E_total if torch.abs(f_E_total) > 1e-9 else 1e-9
        embeddings[:, E_idx] /= f_E_total

    return embeddings


def compute_gqw_torch(graph, node_embeddings, max_hop, device='cpu'):
    embeddings_tensor = torch.from_numpy(node_embeddings).float().to(device)

    hop_mats = compute_shortest_path_adjacency(graph, max_hop, device)

    aggregated = torch.zeros_like(embeddings_tensor)
    for hop in range(1, max_hop + 1):
        agg_out = torch.sparse.mm(hop_mats[hop], embeddings_tensor)

        agg_in = torch.sparse.mm(hop_mats[hop].t(), embeddings_tensor)

        aggregated += agg_out
        aggregated += agg_in

    aggregated += embeddings_tensor
    final_output = aggregated

    return final_output.cpu().numpy()


def compute_hamiltonian_eigh(g: Graph, k=15000):
    if not g.is_large_graph:
        k = len(g)
    cache_file = rw_dir.get_cached_eigh_file_laplacian(g.graph_tag)

    parts = cache_file.rsplit('.', 1)
    cache_file = f"{parts[0]}_{k}.{parts[1]}"

    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
            return cache_data['eigenvalues'], cache_data['eigenvectors']

    if g.is_large_graph:
        L = laplacian(g)
        L_float = L.astype('float64')
        eigenvalues, eigenvectors = eigsh(L_float, k=k, sigma=1e-10, which='LM', mode='cayley')
    else:
        L = laplacian(g)
        eigenvalues, eigenvectors = np.linalg.eigh(L)

    with open(cache_file, 'wb') as f:
        eigh_dic = {'eigenvalues': eigenvalues, 'eigenvectors': eigenvectors}
        pickle.dump(eigh_dic, f)

    return eigenvalues, eigenvectors



