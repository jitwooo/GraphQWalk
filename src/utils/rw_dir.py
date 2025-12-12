import os

root_path = '/home/xxx/GraphQWalk'
data_path = '/home/xxx/GraphQWalk/data'


def is_path(path_name):
    result_ = os.path.join(root_path, path_name)
    if not os.path.exists(result_):
        os.mkdir(result_)

def layout_path(layout_name):
    return os.path.join(data_path, 'graph', f"{layout_name}.json")


def result_path(experiment_name, file_name):
    is_path('results')
    results = os.path.join(root_path, 'results', experiment_name)
    if not os.path.exists(results):
        os.mkdir(results)

    return os.path.join(results, file_name)


def temp_file_path(temp_name, file_name):
    is_path('temp_files')
    temp_path = os.path.join(root_path, 'temp_files', temp_name)
    if not os.path.exists(temp_path):
        os.mkdir(temp_path)

    return os.path.join(temp_path, file_name)


def log_file_path(experiment_name, file_name):
    is_path('log_files')
    log_path = os.path.join(root_path, 'log_files', f"{experiment_name}")
    if not os.path.exists(log_path):
        os.mkdir(log_path)
    return os.path.join(log_path, file_name)


def graph_edges_path(graph_name):
    # data_path = os.path.join(root_path, 'data')
    return os.path.join(data_path, 'graph', f"{graph_name}.edgelist")


def alignment_mapping_path(graph_name, noisy):
    return os.path.join(data_path, 'graph', f"{graph_name}_mapping_{int(noisy * 100)}.json")


def graph_label_path(graph_name, label_type):
    label_dir = os.path.join(data_path, 'directed_label')
    if not os.path.exists(label_dir):
        os.mkdir(label_dir)
    # data_path = os.path.join(root_path, 'data')
    return os.path.join(data_path, 'directed_label', '_'.join([graph_name, label_type]).rstrip("_") + ".label")


def node_name_path(graph_name):
    # data_path = os.path.join(root_path, 'data')
    return os.path.join(data_path, 'graph', f"{graph_name}.dict")


def get_reindex_dict_path(graph_name: str):
    dir_path = os.path.join(data_path, 'cache_data', "reindex_dict")
    if not os.path.exists(dir_path):
        os.mkdir(dir_path)
    return os.path.join(dir_path, graph_name)



def get_cached_eigh_file_laplacian(graph_name: str):
    cached_path = os.path.join(data_path, 'cache_data')
    if not os.path.exists(cached_path):
        os.mkdir(cached_path)
    cached_path = os.path.join(data_path, 'cache_data', 'laplacian')
    if not os.path.exists(cached_path):
        os.mkdir(cached_path)
    cached_path = os.path.join(data_path, 'cache_data', 'laplacian', "eigh")
    if not os.path.exists(cached_path):
        os.mkdir(cached_path)
    # f'{cache_key}.pkl'
    return os.path.join(cached_path, f'{graph_name}.pkl')



def get_maxsim_label_path(graph_name):
    return os.path.join(data_path, 'maxsim_labels', f'{graph_name}_label.txt')


def get_semb_labels(graph_name):
    return os.path.join(data_path, 'semb_labels', f'{graph_name}_label.txt')
