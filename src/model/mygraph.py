import networkx as nx


class Graph(nx.Graph):
    def __init__(self, incoming_graph_data=None, **attr):
        super().__init__(incoming_graph_data=incoming_graph_data, **attr)
        if hasattr(self, "_graph_tag"):
            raise TypeError(f"{type(super())} has attr _graph_tag")
        self._graph_tag = None
        self._is_large_graph = False

    def set_graph_tag(self, graph_tag):
        self._graph_tag = graph_tag

    def set_is_large(self, is_large):
        self._is_large_graph = is_large

    @property
    def graph_tag(self):
        return self._graph_tag

    @property
    def is_large_graph(self):
        return self._is_large_graph

