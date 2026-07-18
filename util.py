import networkx as nx
import numpy as np
import random
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold
import pandas as pd
from rdkit import Chem
import deepchem as dc


data_smiles = []
data_label = []

class S2VGraph(object):
    def __init__(self, g, label, node_tags=None, node_features=None):
        '''
            g: a networkx graph
            label: an integer graph label
            node_tags: a list of integer node tags
            node_features: a torch float tensor, one-hot representation of the tag that is used as input to neural nets
            edge_mat: a torch long tensor, contain edge list, will be used to create torch sparse tensor
            neighbors: list of neighbors (without self-loop)
        '''
        self.label = label
        self.g = g
        self.node_tags = node_tags
        self.neighbors = []
        self.node_features = np.array([])
        self.edge_mat = 0
        self.max_neighbor = 0

def smilesToGraph(filename):  #smiles to graph
    df = pd.read_csv(filename)
    result = []
    node_features = []
    graphdata = []
    
    featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)
    for i in range(len(df)):
        smiles = df.loc[i, 'SMILES']
        Label = df.loc[i, 'LABEL']
        #featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)
        out = featurizer.featurize(smiles)
        data_smiles.append(smiles)
        data_label.append(Label)
        nodeNum = out[0].node_features.shape[0]
        edgeNum = out[0].edge_index.shape[1]
        a = out[0].edge_index
        features = out[0].node_features
    
        arr = []
        for j in range(nodeNum):
            row = []
            for k in range(edgeNum):
                if a[0][k] == j:
                    row.append(a[1][k])
            row.insert(0,len(row))
            row.insert(0,Label)
            arr.append(row)
        result.append(arr)
        node_features.append(features)
    
    
    for i in range(len(node_features)):
        temp = []
        arr = result[i]
        temp.append("{0} {1}".format(len(arr),arr[0][0]))
        for j in range(len(arr)):
            temp.append(" ".join(map(str,arr[j])))
        fea = node_features[i]
        for j in range(len(fea)):
            temp.append(" ".join(map(str,fea[j])))
        graphdata.append(temp)
    return graphdata

def load_data(dataset, degree_as_tag):
    '''
        dataset: name of dataset
        test_proportion: ratio of test train split
        seed: random seed for random splitting of dataset
    '''

    print('loading data')
    g_list = []
    label_dict = {}
    feat_dict = {}
    temp_features = []

    with open('../dataset/%s/%s.txt' % (dataset, dataset), 'r') as f:
        graphdata = smilesToGraph("dataset.csv")
        n_g = int(len(graphdata))
        for i in range(n_g):
            #print(graphdata[i])
            row = graphdata[i][0].strip().split()
            row[1] = int(float(row[1]))
            n, l = [int(w) for w in row]
            if not l in label_dict:
                mapped = len(label_dict)
                label_dict[l] = mapped
            g = nx.Graph()
            node_tags = []
            node_features = []
            n_edges = 0
            for j in range(n):
                g.add_node(j)
                row = graphdata[i][0+j].strip().split()
                row[1] = int(float(row[1]))
                tmp = int(row[1]) + 2
                if tmp == len(row):
                    # no node attributes
                    row[0] = int(float(row[0]))
                    row = [int(w) for w in row]
                    attr = None
                else:
                    row, attr = [int(w) for w in row[:tmp]], np.array([float(w) for w in row[tmp:]])
                if not row[0] in feat_dict:
                    mapped = len(feat_dict)
                    feat_dict[row[0]] = mapped
                node_tags.append(feat_dict[row[0]])

                if tmp > len(row):
                    node_features.append(attr)

                n_edges += row[1]
                for k in range(2, len(row)):
                    g.add_edge(j, row[k])

            arr_temp = []
            for j in range(n):
                row = graphdata[i][n+1+j].strip().split()
                #print(row)
                arr_temp.append(row)
            temp = np.array(arr_temp, dtype=np.float32)
            temp_features.append(temp)

            assert len(g) == n
            g_list.append(S2VGraph(g, l, node_tags))
            

    
    #add labels and edge_mat       
    for g in g_list:
        g.neighbors = [[] for i in range(len(g.g))]
        for i, j in g.g.edges():
            g.neighbors[i].append(j)
            g.neighbors[j].append(i)
        degree_list = []
        for i in range(len(g.g)):
            g.neighbors[i] = g.neighbors[i]
            degree_list.append(len(g.neighbors[i]))
        g.max_neighbor = max(degree_list)

        g.label = label_dict[g.label]

        edges = [list(pair) for pair in g.g.edges()]
        edges.extend([[i, j] for j, i in edges])

        deg_list = list(dict(g.g.degree(range(len(g.g)))).values())

        g.edge_mat = np.transpose(np.array(edges, dtype=np.int32), (1,0))

    
    if degree_as_tag:
        for g in g_list:
            g.node_tags = list(dict(g.g.degree).values())

    #Extracting unique tag labels   
    tagset = set([])
    for g in g_list:
        tagset = tagset.union(set(g.node_tags))

    tagset = list(tagset)
    tag2index = {tagset[i]:i for i in range(len(tagset))}

    for i in range(len(g_list)):
        temp = temp_features[i]
        g_list[i].node_features = temp
        
        
    print('# classes: %d' % len(label_dict))
    print('# maximum node tag: %d' % len(tagset))
    print("# data: %d" % len(g_list))
    
    return g_list, len(label_dict)

def separate_data(graph_list, fold_idx, seed=0):
    assert 0 <= fold_idx and fold_idx < 10, "fold_idx must be from 0 to 9."
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)

    labels = [graph.label for graph in graph_list]
    idx_list = []
    for idx in skf.split(np.zeros(len(labels)), labels):
        idx_list.append(idx)
    train_idx, test_idx = idx_list[fold_idx]

    train_graph_list = [graph_list[i] for i in train_idx]
    test_graph_list = [graph_list[i] for i in test_idx]
    for i in range(len(test_graph_list)):
        train_graph_list.append(test_graph_list[i])
    
    train_graph_list.clear()
    graphSize = len(graph_list)
    for i in range(graphSize):
        train_graph_list.append(graph_list[i])

    return train_graph_list, test_graph_list

"""Get indexes of train and test sets"""
def separate_data_idx(graph_list, fold_idx, seed=0):
    assert 0 <= fold_idx and fold_idx < 10, "fold_idx must be from 0 to 9."
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)

    labels = [graph.label for graph in graph_list]
    idx_list = []
    for idx in skf.split(np.zeros(len(labels)), labels):
        idx_list.append(idx)
    train_idx, test_idx = idx_list[fold_idx]
    

    return train_idx, test_idx

"""Convert sparse matrix to tuple representation."""
def sparse_to_tuple(sparse_mx):
    def to_tuple(mx):
        if not sp.isspmatrix_coo(mx):
            mx = mx.tocoo()
        coords = np.vstack((mx.row, mx.col)).transpose()
        values = mx.data
        shape = mx.shape
        return coords, values, shape

    if isinstance(sparse_mx, list):
        for i in range(len(sparse_mx)):
            sparse_mx[i] = to_tuple(sparse_mx[i])
    else:
        sparse_mx = to_tuple(sparse_mx)

    return sparse_mx