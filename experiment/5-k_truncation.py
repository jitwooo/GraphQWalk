from tqdm import tqdm
from datetime import datetime

from semb.evaluations.classification import *
from utils.load_graph import load_undirected_graph
from utils.rw_dir import get_semb_labels
from utils.log import get_logger
from utils.parameters import search_grid_generator, Params

from model.graphQwalk import GraphQWalk

def embeddings_matrix2dict(embedding_matrix):
    embedding_dict = {}
    for i in range(len(embedding_matrix)):
        embedding_dict[i] = embedding_matrix[i]
    return embedding_dict


def get_semb_label_dict(graph_name):
    label_path = get_semb_labels(graph_name)
    labels_dict = {}
    with open(label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    first_num = int(parts[0])
                    second_num = int(parts[1])
                    labels_dict[first_num] = second_num

    return labels_dict


def get_gqw_embeddings(g, sigma, time, E_seq_len, hop, device='cpu', k=100):
    n_jobs = 1
    compute_model = GraphQWalk()
    compute_model.set_graph(g)
    compute_model.set_E_seq_len(E_seq_len)
    compute_model.set_sigma(sigma)
    compute_model.set_time(time)

    compute_model.set_maxhop(hop)

    embeddings = compute_model.get_embeddings(device=device, n_jobs=n_jobs, k=k)
    return embeddings

class CurParams(Params):
    def __init__(self) -> None:
        super().__init__()
        self._hop = None
        self._sigma = None
        self._T = None

    def update(self, other):
        self._hop = other._hop
        self._sigma = other._sigma
        self._T = other._T

    def to_str(self):
        return f"time:{self._T}_sigma:{self._sigma}_hop:{self._hop}"

if __name__ == '__main__':
    datasets = ['PPI']
    classifiers = ['KNN']
    classifier_name = 'KNN'

    device = 'cpu'


    E_seq_len = 128
    sigma_range = [0.5]
    hop_range = [1]
    time_range = [0.5]
    k_range = [60]



    for graph_name in datasets:
        print('='*20 + graph_name + '='*20)
        print(f"total iter: {len(sigma_range) * len(hop_range) * len(time_range) * len(k_range)}")

        logger = get_logger(f"k_truncation", f"{graph_name}_gqw")
        logger.info(f"dataset: {graph_name} --- find best parameters of node classify --- {classifier_name}")
        logger.info(f"time_range = {time_range}")
        logger.info(f"sigma_range:{sigma_range}")
        logger.info(f"hop_range:{hop_range}")
        logger.info(f"k_range:{k_range}")

        g = load_undirected_graph(graph_name)
        g.set_is_large(True)
        print(f"number of nodes: {len(g)}")
        labels_dict = get_semb_label_dict(graph_name)

        for sigma, time, hop, k in tqdm(search_grid_generator(sigma_range, time_range, hop_range, k_range)):
            logger.info(f"k: {k}")
            start_time = datetime.now()
            embeddings = get_gqw_embeddings(g, sigma, time, E_seq_len, hop, device, k=k)

            total_embedding_time = datetime.now() - start_time
            logger.info(f"total embedding seconds: {total_embedding_time.total_seconds()}s")

            embeddings_dict = embeddings_matrix2dict(embeddings)

            dict_classification = perform_classification(embeddings_dict, labels_dict, classifier=classifier_name)

            logger.info(f"accuracy: {dict_classification['overall']['accuracy']['mean']}")
            logger.info(f"f1 macro: {dict_classification['overall']['f1_macro']['mean']}")
            logger.info(f"f1 micro: {dict_classification['overall']['f1_micro']['mean']}")

            logger.info('=' * 60)



