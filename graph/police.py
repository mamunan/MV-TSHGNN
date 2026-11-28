import sys
import numpy as np

sys.path.extend(['../'])
from graph import tools

num_node = 18
self_link = [(i, i) for i in range(num_node)]
inward_ori_index = [(1, 2),  (2, 3), (3, 4), (1, 5),(5, 6),(6,7),(1,8),(8,9),(9,10),
                    (1,11),(11,12),(12,13),(1,0),(0,14),(14,16),(0,15),(15,17)]
inward = [(i - 1, j - 1) for (i, j) in inward_ori_index]
outward = [(j, i) for (i, j) in inward]
neighbor = inward + outward

class Graph:
    def __init__(self, labeling_mode='spatial'):
        self.num_node = num_node
        self.self_link = self_link
        self.inward = inward
        self.outward = outward
        self.neighbor = neighbor
        self.A, self.G = self.get_adjacency_matrix(labeling_mode)

    def get_adjacency_matrix(self, labeling_mode=None):
        if labeling_mode is None:
            return self.A, self.G
        if labeling_mode == 'spatial':
            A, G = tools.get_spatial_graph(num_node, self_link, inward, outward)
        else:
            raise ValueError()
        return A, G
