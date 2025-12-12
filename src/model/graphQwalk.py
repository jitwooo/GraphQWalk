from model.lib import qw_compute_loop_only, compute_gqw_torch
from model.lib import compute_hamiltonian_eigh, laplacian
from model.mygraph import Graph

import torch
import numpy as np
import joblib


class QW:
    def __init__(self, matrix_func=laplacian) -> None:
        self.E_seq_len = None
        self._sigma = None
        self.T = None
        self._g = None
        self._reindex_dict = None
        self._embedding_vec = None
        self._is_embed = False

        self._matrix_func = matrix_func

        self.model_name = 'QW'

    def set_graph(self, g: Graph) -> None:
        self._g = g

    def set_E_seq_len(self, E_seq_len):
        self.E_seq_len = E_seq_len

    def set_sigma(self, sigma):
        self._sigma = sigma

    def set_time(self, time):
        self.T = time

    def set_parameters(self, graph, E_seq_len, sigma, time):
        self._g = graph
        self.E_seq_len = E_seq_len
        self._sigma = sigma
        self.T = time

    def _calculate_embeddings(self, k=15000, device='cpu', n_jobs: int = 1):
        if n_jobs == -1:
            n_jobs = joblib.cpu_count()
        else:
            n_jobs = min(n_jobs, joblib.cpu_count())

        if device == 'cuda':
            n_jobs = 1

        devices = [torch.device('cpu') for _ in range(n_jobs)]

        eigenvalues_np, eigenvectors_np = compute_hamiltonian_eigh(self._g, k)

        N, K = eigenvectors_np.shape

        eigenvalues = torch.tensor(eigenvalues_np, dtype=torch.float32, device=device)  # 保留在 CPU 内存
        eigenvectors = torch.tensor(eigenvectors_np, dtype=torch.float32, device=device)

        log_eigenvalue = eigenvalues.clone()
        log_eigenvalue[torch.abs(log_eigenvalue) <= 1e-4] = 1e-4
        log_eigenvalue = torch.log(log_eigenvalue)

        E_seq = torch.linspace(torch.min(log_eigenvalue),
                               torch.max(log_eigenvalue),
                               self.E_seq_len,
                               device=device)

        del log_eigenvalue
        del eigenvalues_np

        eigenvec_sq = eigenvectors ** 2

        del eigenvectors_np
        del eigenvectors
        torch.cuda.empty_cache()

        lambda_i = eigenvalues.view(K, 1)
        lambda_j = eigenvalues.view(1, K)

        del eigenvalues

        lambda_diff = lambda_j - lambda_i

        lambda_diff.mul_(self.T)
        lambda_diff.div_(np.pi)
        sinc_part = torch.sinc(lambda_diff)

        del lambda_diff
        torch.cuda.empty_cache()

        e_seq_chunks = torch.tensor_split(E_seq, n_jobs)

        embeddings_chunks = joblib.Parallel(prefer='processes', n_jobs=n_jobs)(
            joblib.delayed(self._parallel_worker)(
                sinc_part,
                eigenvec_sq,
                lambda_i,
                lambda_j,
                e_seq_chunk,
                self._sigma,
                device
            )
            for e_seq_chunk in e_seq_chunks
        )
        embeddings = torch.cat(embeddings_chunks, dim=1)

        return embeddings.cpu().numpy()

    def _parallel_worker(self, sinc_part, eigenvec_sq, lambda_i, lambda_j, e_seq_chunk, sigma, device):
        return qw_compute_loop_only(
            sinc_part=sinc_part,
            eigenvec_sq=eigenvec_sq,
            lambda_i=lambda_i,
            lambda_j=lambda_j,
            E_seq_chunk=e_seq_chunk,
            sigma=sigma,
            device=device
        )

    def _get_embed(self, k=15000, device='cpu', n_jobs: int = 1):
        if not self._is_embed:
            self._is_embed = True
            self._embedding_vec = self._calculate_embeddings(k, device=device, n_jobs=n_jobs)
        return self._embedding_vec

    def get_embeddings(self, k=15000, device='cpu', n_jobs: int = 1):
        return self._get_embed(k, device, n_jobs=n_jobs)


class GraphQWalk(QW):
    def __init__(self) -> None:
        super().__init__()
        self._maxhop = None
        self.model_name = 'GraphQWalk'

    def set_maxhop(self, max_hop):
        self._maxhop = max_hop

    def set_parameters(self, graph, time, maxhop, sigma, E_seq_len):
        self._g = graph
        self.E_seq_len = E_seq_len
        self._sigma = sigma
        self.T = time
        self._maxhop = maxhop

    def get_embeddings(self, k=15000, device='cpu', n_jobs: int = 1):
        super()._get_embed(k=k, device=device, n_jobs=n_jobs)
        return compute_gqw_torch(self._g, self._embedding_vec, self._maxhop, device=device)
