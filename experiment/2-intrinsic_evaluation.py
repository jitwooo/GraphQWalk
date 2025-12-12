import json
from semb.undireted_evaluation import intrinsic_evaluation, concor, maxsim, catrege
from utils.load_graph import load_undirected_graph
from utils.rw_dir import result_path

from model.graphQwalk import QW, GraphQWalk
import numpy as np


def embeddings_dict2matrix(embeddings_dict):
    sorted_indices = sorted(embeddings_dict.keys())
    ordered_vectors = [embeddings_dict[i] for i in sorted_indices]
    embedding_matrix = np.array(ordered_vectors)
    return embedding_matrix


def get_QW_embeddings(g, sigma, time, E_seq_len, device='cpu'):
    compute_model = QW()

    compute_model.set_parameters(graph=g, E_seq_len=E_seq_len, sigma=sigma, time=time)
    embeddings = compute_model.get_embeddings(device=device)
    return embeddings


def get_graphQwalk_embeddings(g, sigma, time, E_seq_len, hop, device='cpu'):
    compute_model = GraphQWalk()

    compute_model.set_parameters(graph=g, E_seq_len=E_seq_len, sigma=sigma, time=time, maxhop=hop)
    embeddings = compute_model.get_embeddings(device=device)
    return embeddings


def get_model_embeddings(model_name, g):
    device = 'cuda'
    sigma = 1
    time = 1
    E_seq_len = 128
    hop = 3

    if model_name == 'QW':
        embeddings = get_QW_embeddings(g, sigma, time, E_seq_len, device)
    elif model_name == 'GraphQWalk':
        embeddings = get_graphQwalk_embeddings(g, sigma, time, E_seq_len, hop, device)
    else:
        embeddings = None

    return embeddings


if __name__ == '__main__':
    # -----------------intrinsic-----------------
    models = ['GraphQWalk', 'QW']
    datasets1 = ['airport_Brazil', 'airport_Europe']
    datasets2 = ['KnittingWheel', 'Reg-Syn']

    for model_name in models:
        model_intrinsic = {}
        for graph_name in datasets1:
            print(f'{model_name}---{graph_name}...')
            g = load_undirected_graph(graph_name=graph_name)

            embeddings = get_model_embeddings(model_name, g)

            concor_S = concor(g)
            maxsim_S = maxsim(g)

            concor_intrinsic_evaluation = intrinsic_evaluation(concor_S, embeddings)
            maxsim_intrinsic_evaluation = intrinsic_evaluation(maxsim_S, embeddings)

            concor_mean = np.mean(concor_intrinsic_evaluation)
            maxsim_mean = np.mean(maxsim_intrinsic_evaluation)

            data_to_save_in = {
                'concor_mean': concor_mean,
                'maxsim_mean': maxsim_mean,
                'concor': concor_intrinsic_evaluation,
                'maxsim': maxsim_intrinsic_evaluation,
            }

            model_intrinsic[graph_name] = data_to_save_in

        for graph_name in datasets2:
            # print(f'{model_name}---{graph_name}...')
            g = load_undirected_graph(graph_name=graph_name)

            embeddings = get_model_embeddings(model_name, g)

            catrege_S = catrege(g)
            catrege_intrinsic_evaluation = intrinsic_evaluation(catrege_S, embeddings)
            catrege_mean = np.mean(catrege_intrinsic_evaluation)

            data_to_save_in = {
                'catrege_mean': catrege_mean,
                'catrege': catrege_intrinsic_evaluation,
            }

            model_intrinsic[graph_name] = data_to_save_in

        file_path_intrinsic = result_path('undirected_intrinsic_evaluation', f'{model_name}_total_intrinsic.json')
        with open(file_path_intrinsic, 'w', encoding='utf-8') as f:
            json.dump(model_intrinsic, f, ensure_ascii=False, indent=4)
        print(f'result write in {file_path_intrinsic}')
