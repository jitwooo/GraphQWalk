from model.mygraph import Graph
from utils import rw_dir
import networkx as nx

def load_undirected_graph(graph_name):
    path = rw_dir.graph_edges_path(graph_name)

    G_original = nx.read_edgelist(path, nodetype=int, create_using=nx.Graph)
    # 2. 创建节点标签映射
    #    为了保证映射的确定性，我们先对原始节点进行排序
    original_nodes = sorted(list(G_original.nodes()))
    # 创建 "原始标签 -> 新索引" 的映射字典
    node_to_idx_map = {old_label: new_label for new_label, old_label in enumerate(original_nodes)}
    # 3. 使用映射关系对图的节点进行重标签
    G_relabeled = nx.relabel_nodes(G_original, node_to_idx_map)

    g = Graph(G_relabeled)
    g.set_graph_tag(graph_name)
    return g