import numpy as np
import random
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from collections import Counter
from matplotlib.animation import FuncAnimation




# ------------------------------------------------------------------------------------
# 1. Functions for generating initial networks
# ------------------------------------------------------------------------------------
def create_initial_er_graph(initial_nodes, probability, seed):                        #Ramdom Graph
    return nx.erdos_renyi_graph(initial_nodes, probability, seed)

def create_initial_graph_ws(initial_nodes, k, p, seed):                               #Watts-Strogatz Graph                         
    return nx.watts_strogatz_graph(n=initial_nodes, k=k, p=p, seed=seed)

def create_initial_graph_ba(initial_nodes, m, seed):                                  #Barabasi-Albert Graph
    return nx.barabasi_albert_graph(n=initial_nodes, m=m, seed=seed)
# ------------------------------------------------------------------------------------



# ------------------------------------------------------------------------------------
# 2. Functions for computing centralities
# ------------------------------------------------------------------------------------
def compute_centralities(G):
    degree = nx.degree_centrality(G)
    between = nx.betweenness_centrality(G)
    close = nx.closeness_centrality(G)
    try:
        eigen = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigen = {node: 0.0 for node in G.nodes()}
    return degree, between, close, eigen
# ------------------------------------------------------------------------------------




# ------------------------------------------------------------------------------------
# 3. Plot inital graph
# ------------------------------------------------------------------------------------
def plot_initial_graphs(G_er, G_ws, G_ba, title="Initial Graphs"):
    fig, axes = plt.subplots(1, 3, figsize=(20, 10))
    

    # Plot ER graph
    pos = nx.spring_layout(G_er)
    nx.draw(G_er, pos, ax=axes[0], with_labels=True, node_color='lightblue', edge_color='gray', node_size=500)
    axes[0].set_title("ER Graph - Random Graph")
    
    # Plot WS graph
    pos = nx.spring_layout(G_ws)
    nx.draw(G_ws, pos, ax=axes[1], with_labels=True, node_color='lightgreen', edge_color='gray', node_size=500)
    axes[1].set_title("WS Graph - Small World Graph")
    
    # Plot BA graph
    pos = nx.spring_layout(G_ba)
    nx.draw(G_ba, pos, ax=axes[2], with_labels=True, node_color='lightcoral', edge_color='gray', node_size=500)
    axes[2].set_title("BA Graph - Scale-Free Graph")
    
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()




# ------------------------------------------------------------------------------------
# Main function to run the DNS Markov model
# ------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# 1. Create initial undirected graphs
# ------------------------------------------------------------------------------------
initial_nodes = 100
probability = 0.5

G_er = create_initial_er_graph(initial_nodes, probability, seed=42)
G_ws = create_initial_graph_ws(initial_nodes, k=2, p=0.5, seed=42)
G_ba = create_initial_graph_ba(initial_nodes, m=2, seed=42)

plot_initial_graphs(G_er, G_ws, G_ba, title="Initial Graphs: ER, WS, BA Models")
# ------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# 2. Compute centralities
# ------------------------------------------------------------------------------------
degree_er, between_er, close_er, eigen_er = compute_centralities(G_er)
degree_ws, between_ws, close_ws, eigen_ws = compute_centralities(G_ws)
degree_ba, between_ba, close_ba, eigen_ba = compute_centralities(G_ba)
# ------------------------------------------------------------------------------------
def dict_to_array(d):
    return np.array([d[k] for k in sorted(d.keys())])

ER = [
    dict_to_array(degree_er),
    dict_to_array(between_er),
    dict_to_array(close_er),
    dict_to_array(eigen_er)
]

WS = [
    dict_to_array(degree_ws),
    dict_to_array(between_ws),
    dict_to_array(close_ws),
    dict_to_array(eigen_ws)
]

BA = [
    dict_to_array(degree_ba),
    dict_to_array(between_ba),
    dict_to_array(close_ba),
    dict_to_array(eigen_ba)
]

data = [ER, WS, BA]

centrality_names = ["Degree", "Betweenness", "Closeness", "Eigenvector"]
network_names = ["Erdős–Rényi (ER)", "Watts–Strogatz (WS)", "Barabási–Albert (BA)"]

fig, axes = plt.subplots(3, 4, figsize=(18, 12), sharex=True, sharey=False)

for row in range(3):          # networks
    for col in range(4):      # centralities
        axes[row, col].plot(
            data[row][col],
            linewidth=2,
            marker='o',
            markersize=3
        )

        # Column titles (top row only)
        if row == 0:
            axes[row, col].set_title(centrality_names[col] + " Centrality", fontsize=12)

        # Row labels (leftmost column only)
        if col == 0:
            axes[row, col].set_ylabel(network_names[row] + "\nCentrality value", fontsize=11)

        # X-axis label only on bottom row
        if row == 2:
            axes[row, col].set_xlabel("Node index", fontsize=11)

        axes[row, col].grid(True, linestyle="--", alpha=0.4)

fig.suptitle(
    "Node-wise Centrality Distributions Across Network Models",
    fontsize=16,
    y=1.02
)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------
# 4. Distribution plots of centralities (same layout: 3 rows × 4 columns)
# ------------------------------------------------------------------------------------

fig2, axes2 = plt.subplots(3, 4, figsize=(18, 12), sharex=False, sharey=False)

for row in range(3):          # ER, WS, BA
    for col in range(4):      # Degree, Betweenness, Closeness, Eigenvector

        axes2[row, col].hist(
            data[row][col],
            bins=20,
            density=True,       # makes it a probability distribution
            alpha=0.7,
            edgecolor="black"
        )

        # Column titles (top row)
        if row == 0:
            axes2[row, col].set_title(
                centrality_names[col] + " Centrality",
                fontsize=12
            )

        # Row labels (leftmost column)
        if col == 0:
            axes2[row, col].set_ylabel(
                network_names[row] + "\nProbability density",
                fontsize=11
            )

        # X-axis labels (bottom row)
        if row == 2:
            axes2[row, col].set_xlabel(
                "Centrality value",
                fontsize=11
            )

        axes2[row, col].grid(True, linestyle="--", alpha=0.4)

fig2.suptitle(
    "Distributions of Node Centralities Across Network Models",
    fontsize=16,
    y=1.02
)

plt.tight_layout()
plt.show()
# ------------------------------------------------------------------------------------
