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
# 1. Functions for generating dynamic networks
# ------------------------------------------------------------------------------------



def create_initial_graph(initial_nodes, probability, seed=1):
    """
    Create an initial random graph using the Erdos-Renyi model.
    :param initial_nodes: Number of initial nodes in the graph.
    :param probability: Probability of edge creation between any two nodes.
    :param seed: Random seed for reproducibility.
    :return: A NetworkX graph object.
    """

    #return nx.erdos_renyi_graph(initial_nodes, probability, seed=seed)
    # Watts-Strogatz Small-World Network
    # return nx.watts_strogatz_graph(n=initial_nodes, k=4, p=0.1, seed=seed)

    # Barabási–Albert Scale-Free Network (Preferential Attachment)
    return nx.barabasi_albert_graph(n=initial_nodes, m=2, seed=seed)

    # Random Regular Graph (each node has the same degree)
    # return nx.random_regular_graph(d=3, n=initial_nodes, seed=seed)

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
#   1.1 Dynamic network generation with preferential attachment
# ------------------------------------------------------------------------------------
def generate_dynamic_network_preferential(initial_nodes, probability, total_snapshots):
    G = create_initial_graph(initial_nodes, probability)
    snapshots = [G.copy()]

    degree_matrix, betweenness_matrix, closeness_matrix, eigenvector_matrix = [], [], [], []

    dc, bc, cc, ec = compute_centralities(G)
    degree_matrix.append(dc)
    betweenness_matrix.append(bc)
    closeness_matrix.append(cc)
    eigenvector_matrix.append(ec)

    for t in range(total_snapshots - 1):
        new_node = len(G.nodes())
        m = random.randint(2, 5)

        nodes = list(G.nodes())
        degrees = [G.degree(n) for n in nodes]
        total_degree = sum(degrees)

        if total_degree > 0:
            probabilities = [deg / total_degree for deg in degrees]
            targets = set(random.choices(nodes, probabilities, k=m))
        else:
            targets = set(random.sample(nodes, min(m, len(nodes))))

        G.add_node(new_node)
        for target in targets:
            G.add_edge(new_node, target)

        snapshots.append(G.copy())

        # Preferential detachment
        for _ in range(random.randint(1, 3)):
            if G.number_of_edges() > 0:
                edge = random.choice(list(G.edges()))
                G.remove_edge(*edge)


        dc, bc, cc, ec = compute_centralities(G)
        degree_matrix.append(dc)
        betweenness_matrix.append(bc)
        closeness_matrix.append(cc)
        eigenvector_matrix.append(ec)

    
    return snapshots, degree_matrix, betweenness_matrix, closeness_matrix, eigenvector_matrix

# ------------------------------------------------------------------------------------
#   1.2 Dynamic network generation with random attachment
# ------------------------------------------------------------------------------------
def generate_dynamic_network_random(initial_nodes, probability, total_snapshots, n=3, m_range=(1, 5),
                                    rand_edge_add_range=(1, 3), rand_edge_del_range=(1, 3), seed=None):
    """
    Generate a dynamic network where at each time step:
    - `n` new nodes are added
    - `n-1` nodes are deleted (randomly)
    - some random edges are added and deleted (rewiring)

    The network therefore grows by exactly 1 node per time step (n - (n-1) = 1).

    :param n: number of nodes arriving each step
    :param m_range: tuple (min, max) number of random attachments per new node
    :param rand_edge_add_range: tuple (min, max) number of random extra edges to add per step
    :param rand_edge_del_range: tuple (min, max) number of random edges to delete per step
    :param seed: random seed for reproducibility
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    G = create_initial_graph(initial_nodes, probability)
    snapshots = [G.copy()]

    degree_matrix, betweenness_matrix, closeness_matrix, eigenvector_matrix = [], [], [], []

    dc, bc, cc, ec = compute_centralities(G)
    degree_matrix.append(dc)
    betweenness_matrix.append(bc)
    closeness_matrix.append(cc)
    eigenvector_matrix.append(ec)

    for t in range(total_snapshots - 1):
        # remember nodes present before this step
        nodes_before = list(G.nodes())

        # --- Add n new nodes with random attachments ---
        max_existing = max(nodes_before) if nodes_before else -1
        new_node_id = max_existing + 1
        for i in range(n):
            G.add_node(new_node_id)
            # attach this new node to a few random existing nodes (if any)
            existing_nodes = list(set(G.nodes()) - {new_node_id})
            if existing_nodes:
                m = random.randint(m_range[0], m_range[1])
                m = min(m, len(existing_nodes))
                targets = random.sample(existing_nodes, m)
                for target in targets:
                    G.add_edge(new_node_id, target)
            new_node_id += 1

        # --- Random extra edge additions (rewiring / random formation) ---
        possible_pairs = [(u, v) for u in G.nodes() for v in G.nodes() if u < v and not G.has_edge(u, v)]
        if possible_pairs:
            add_k = random.randint(rand_edge_add_range[0], rand_edge_add_range[1])
            add_k = min(add_k, len(possible_pairs))
            for u, v in random.sample(possible_pairs, add_k):
                G.add_edge(u, v)

        # --- Delete exactly n-1 nodes randomly ---
        delete_count = min(n - 1, max(0, G.number_of_nodes() - 1))
        if delete_count > 0:
            delete_candidates = list(G.nodes())
            # choose nodes to delete randomly (can include newly added nodes)
            nodes_to_delete = random.sample(delete_candidates, delete_count)
            for node in nodes_to_delete:
                if node in G:
                    G.remove_node(node)

        # --- Random edge deletions beyond node deletions ---
        if G.number_of_edges() > 0:
            del_k = random.randint(rand_edge_del_range[0], rand_edge_del_range[1])
            del_k = min(del_k, G.number_of_edges())
            for _ in range(del_k):
                edge = random.choice(list(G.edges()))
                if G.has_edge(*edge):
                    G.remove_edge(*edge)

        snapshots.append(G.copy())

        dc, bc, cc, ec = compute_centralities(G)
        degree_matrix.append(dc)
        betweenness_matrix.append(bc)
        closeness_matrix.append(cc)
        eigenvector_matrix.append(ec)

    return snapshots, degree_matrix, betweenness_matrix, closeness_matrix, eigenvector_matrix


# ------------------------------------------------------------------------------------
# 2. Centrality plottting functions for dynamic network
# ------------------------------------------------------------------------------------

def plot_centrality_evolution(matrix, name, node_ids=None, ax=None):
    df = pd.DataFrame(matrix)
    df.index = [f"t={i+1}" for i in range(len(matrix))]

    if node_ids is None:
        node_ids = sorted(set().union(*[set(snap.keys()) for snap in matrix]))[:5]

    if ax is None:
        plt.figure(figsize=(10, 6))
        ax = plt.gca()
    
    for node in node_ids:
        values = [snap.get(node, 0) for snap in matrix]
        ax.plot(range(1, len(matrix)+1), values, marker='o', label=f"Node {node}")

    ax.set_title(f"{name} Over Time")
    ax.set_xlabel("Time Step")
    ax.set_ylabel(f"{name} Value")
    ax.legend()
    ax.grid(True)

def plot_actual_vs_binned_centrality(matrix, bins, labels, node_ids=None):
    df = pd.DataFrame(matrix)
    df.index = [f"t={i+1}" for i in range(len(matrix))]
    if node_ids is None:
        node_ids = sorted(set().union(*[set(snap.keys()) for snap in matrix]))[:5]

    # Discretize values
    state_sequences = discretize_values(matrix, bins=bins, labels=labels)

    for node in node_ids:
        actual = [snap.get(node, 0) for snap in matrix]
        binned = state_sequences[node]
        plt.figure(figsize=(12, 4))
        plt.plot(range(1, len(actual)+1), actual, marker='o', label="Actual Degree Centrality")
        plt.scatter(range(1, len(actual)+1), actual, c=[labels.index(b) for b in binned], cmap='viridis', s=80, label="Binned State")
        for t, val, bin_label in zip(range(1, len(actual)+1), actual, binned):
            plt.text(t, val, bin_label, fontsize=8, ha='right', va='bottom', rotation=45)
        plt.title(f"Node {node}: Actual vs Binned Degree Centrality")
        plt.xlabel("Time Step")
        plt.ylabel("Degree Centrality")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

def plot_actual_vs_predicted_bins_at_timestep(matrix, bins, labels, time_step, transition_matrix):
    """
    Plots actual vs predicted degree centrality bins for all nodes at a given time step.
    """
    # Discretize all values
    state_sequences = discretize_values(matrix, bins=bins, labels=labels)
    nodes = sorted(state_sequences.keys())
    actual_bins = []
    predicted_bins = []

    for node in nodes:
        # Actual bin at this time step
        if len(state_sequences[node]) > time_step:
            actual_bin = state_sequences[node][time_step]
        else:
            actual_bin = None
        actual_bins.append(labels.index(actual_bin) if actual_bin else None)

        # Predicted bin: use previous state and Markov model
        if time_step > 0 and len(state_sequences[node]) > time_step - 1:
            prev_bin = state_sequences[node][time_step - 1]
            pred_bin = predict_next_state(prev_bin, transition_matrix)
            predicted_bins.append(labels.index(pred_bin))
        else:
            predicted_bins.append(None)

    plt.figure(figsize=(12, 5))
    plt.plot(nodes, actual_bins, 'o-', label="Actual Bin")
    plt.plot(nodes, predicted_bins, 's--', label="Predicted Bin")
    plt.xlabel("Node ID")
    plt.ylabel("Bin Index")
    plt.title(f"Actual vs Predicted Degree Centrality Bins at Time Step {time_step+1}")
    plt.yticks(range(len(labels)), labels)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def animate_actual_vs_predicted_bins(matrix, bins, labels, transition_matrix, interval=300):
    """
    Animates actual vs predicted degree centrality bins for all nodes over all time steps.
    """
    state_sequences = discretize_values(matrix, bins=bins, labels=labels)
    nodes = sorted(state_sequences.keys())
    T = len(matrix)

    fig, ax = plt.subplots(figsize=(12, 5))

    def update(time_step):
        ax.clear()
        actual_bins = []
        predicted_bins = []
        for node in nodes:
            # Actual bin at this time step
            if len(state_sequences[node]) > time_step:
                actual_bin = state_sequences[node][time_step]
            else:
                actual_bin = None
            actual_bins.append(labels.index(actual_bin) if actual_bin else None)

            # Predicted bin: use previous state and Markov model
            if time_step > 0 and len(state_sequences[node]) > time_step - 1:
                prev_bin = state_sequences[node][time_step - 1]
                pred_bin = predict_next_state(prev_bin, transition_matrix)
                predicted_bins.append(labels.index(pred_bin))
            else:
                predicted_bins.append(None)

        ax.plot(nodes, actual_bins, 'o-', label="Actual Bin")
        ax.plot(nodes, predicted_bins, 's--', label="Predicted Bin")
        ax.set_xlabel("Node ID")
        ax.set_ylabel("Bin Index")
        ax.set_title(f"Actual vs Predicted Degree Centrality Bins at Time Step {time_step+1}")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.legend()
        ax.grid(True)
        ax.set_ylim(-0.5, len(labels)-0.5)

    anim = FuncAnimation(fig, update, frames=range(T), interval=interval, repeat=False)
    plt.show()
# ------------------------------------------------------------------------------------
# 3. Markov Chain and Transition Matrix 1st order (5 Bins)
# ------------------------------------------------------------------------------------

def discretize_values(matrix, bins=[0.00, 0.01, 0.02, 0.03, 0.04, 0.05], labels=["Very Low", "Low", "Medium", "High", "Very High"]):
    state_sequences = {}
    for node in set().union(*[snap.keys() for snap in matrix]):
        node_sequence = []
        for t in range(len(matrix)):
            value = matrix[t].get(node, 0.0)
            for i in range(len(bins) - 1):
                if bins[i] <= value <= bins[i + 1]:
                    node_sequence.append(labels[i])
                    break
        state_sequences[node] = node_sequence
    return state_sequences

def compute_transition_matrix(state_sequences, labels=["Very Low", "Low", "Medium", "High", "Very High"]):
    transition_counts = {a: {b: 0 for b in labels} for a in labels}

    for sequence in state_sequences.values():
        for i in range(len(sequence) - 1):
            current_state = sequence[i]
            next_state = sequence[i + 1]
            transition_counts[current_state][next_state] += 1

    transition_probs = {a: {} for a in labels}
    for a in labels:
        total = sum(transition_counts[a].values())
        if total == 0:
            transition_probs[a] = {b: 0.0 for b in labels}
        else:
            transition_probs[a] = {b: transition_counts[a][b] / total for b in labels}
    return transition_probs

def predict_next_state(current_state, transition_matrix):
    states = list(transition_matrix[current_state].keys())
    probabilities = list(transition_matrix[current_state].values())
    return random.choices(states, probabilities)[0]

# ------------------------------------------------------------------------------------
# Main function
# ------------------------------------------------------------------------------------

def compare_prediction_accuracy(centrality_name, matrix, reference_state_sequences):
    state_sequences = discretize_values(matrix)
    transition_matrix = compute_transition_matrix(state_sequences)

    # Only include nodes with non-empty state sequences
    latest_state = {node: states[-1] for node, states in state_sequences.items() if states}
    predicted_next_states = {
        node: predict_next_state(current_state, transition_matrix)
        for node, current_state in latest_state.items()
    }

    true_states_next = {}
    for node, states in reference_state_sequences.items():
        if len(states) >= len(matrix) and states:
            true_states_next[node] = states[-1]

    correct = 0
    total = 0
    comparison = []

    for node, predicted in predicted_next_states.items():
        actual = true_states_next.get(node)
        if actual is not None:
            comparison.append((node, actual, predicted))
            if actual == predicted:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    print(f"\n\033[1m{centrality_name} Prediction Accuracy:\033[0m {accuracy:.2f} ({correct}/{total})")

    actual_list = [a for _, a, _ in comparison]
    predicted_list = [p for _, _, p in comparison]

    cm = confusion_matrix(actual_list, predicted_list, labels=["Very Low", "Low", "Medium", "High", "Very High"])
    
    return accuracy, cm

def degree_centrality_bounds(G, N_n):
    """
    Calculate upper and lower bounds for degree centrality for all nodes in G.
    Returns dicts: lower_bounds, upper_bounds
    """
    N = G.number_of_nodes()
    lower_bounds = {}
    upper_bounds = {}
    for node in G.nodes():
        N_v = G.degree(node)
        if N > 1:
            lower = N_v / (N - 1 + N_n)
            upper = N_v + N_n / (N - 1 + N_n)
        else:
            lower = upper = 0
        lower_bounds[node] = lower
        upper_bounds[node] = upper
    return lower_bounds, upper_bounds

def betweenness_centrality_bounds(G):
    """
    Calculate upper and lower bounds for betweenness centrality for all nodes in G.
    Returns dicts: lower_bounds, upper_bounds
    """
    N = G.number_of_nodes()
    lower_bounds = {}
    upper_bounds = {}
    for node in G.nodes():
        lower = 0.0
        upper = (N - 1) * (N - 2) / 2 if not G.is_directed() else (N - 1) * (N - 2)
        lower_bounds[node] = lower
        upper_bounds[node] = upper
    return lower_bounds, upper_bounds

def calculate_bins_from_bounds(lower_bounds, upper_bounds, num_bins=5):
    """
    Calculate bin edges based on min(lower_bounds) and max(upper_bounds).
    """
    min_bound = min(lower_bounds.values())
    max_bound = max(upper_bounds.values())
    bins = np.linspace(min_bound, max_bound, num_bins + 1)
    return bins

# Run main flow
initial_nodes = 5
probability = 0.5
total_snapshots = 150

# For preferential attachment
# snapshots, degree_matrix, betweenness_matrix, closeness_matrix, eigenvector_matrix = generate_dynamic_network_preferential(initial_nodes, probability, total_snapshots)

# For random attachment
snapshots, degree_matrix, betweenness_matrix, closeness_matrix, eigenvector_matrix = generate_dynamic_network_random(initial_nodes, probability, total_snapshots)

# Plot centrality evolution
fig_centrality, axes_centrality = plt.subplots(2, 2, figsize=(15, 10))

plot_centrality_evolution(degree_matrix, "Degree Centrality", ax=axes_centrality[0, 0])
plot_centrality_evolution(betweenness_matrix, "Betweenness Centrality", ax=axes_centrality[0, 1])
plot_centrality_evolution(closeness_matrix, "Closeness Centrality", ax=axes_centrality[1, 0])
plot_centrality_evolution(eigenvector_matrix, "Eigenvector Centrality", ax=axes_centrality[1, 1])

fig_centrality.suptitle("Centrality Evolution Over Time", fontsize=16)
plt.tight_layout()
plt.show()


# Comparison based on degree centrality
degree_states = discretize_values(degree_matrix)
degree_transition_matrix = compute_transition_matrix(degree_states)

# Predict next state for degree centrality and compare
degree_acc, degree_cm = compare_prediction_accuracy("Degree Centrality", degree_matrix, degree_states)

# Compare prediction for other centralities using degree-based states as ground truth
between_acc, between_cm = compare_prediction_accuracy("Betweenness Centrality", betweenness_matrix, degree_states)
close_acc, close_cm = compare_prediction_accuracy("Closeness Centrality", closeness_matrix, degree_states)
eigen_acc, eigen_cm = compare_prediction_accuracy("Eigenvector Centrality", eigenvector_matrix, degree_states)

# Plot confusion matrices in one figure
fig_cm, axes_cm = plt.subplots(2, 2, figsize=(15, 12))

# Degree Centrality
disp1 = ConfusionMatrixDisplay(confusion_matrix=degree_cm, display_labels=["Very Low", "Low", "Medium", "High", "Very High"])
disp1.plot(ax=axes_cm[0, 0], cmap='Blues')
axes_cm[0, 0].set_title("Degree Centrality")

# Betweenness Centrality
disp2 = ConfusionMatrixDisplay(confusion_matrix=between_cm, display_labels=["Very Low", "Low", "Medium", "High", "Very High"])
disp2.plot(ax=axes_cm[0, 1], cmap='Blues')
axes_cm[0, 1].set_title("Betweenness Centrality")

# Closeness Centrality
disp3 = ConfusionMatrixDisplay(confusion_matrix=close_cm, display_labels=["Very Low", "Low", "Medium", "High", "Very High"])
disp3.plot(ax=axes_cm[1, 0], cmap='Blues')
axes_cm[1, 0].set_title("Closeness Centrality")

# Eigenvector Centrality
disp4 = ConfusionMatrixDisplay(confusion_matrix=eigen_cm, display_labels=["Very Low", "Low", "Medium", "High", "Very High"])
disp4.plot(ax=axes_cm[1, 1], cmap='Blues')
axes_cm[1, 1].set_title("Eigenvector Centrality")

fig_cm.suptitle("Confusion Matrices - Prediction Accuracy", fontsize=16)
plt.tight_layout()
plt.show()

# Plot actual vs binned centrality
bins = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
labels = ["Very Low", "Low", "Medium", "High", "Very High"]

#plot_actual_vs_binned_centrality(degree_matrix, bins, labels)
#plot_actual_vs_binned_centrality(betweenness_matrix, bins, labels)
#plot_actual_vs_binned_centrality(closeness_matrix, bins, labels)
#plot_actual_vs_binned_centrality(eigenvector_matrix, bins, labels)

def plot_centrality_with_bounds(matrix, N_n):
    """
    Plots degree centrality for 3 selected nodes with upper and lower bounds.
    """
    node_ids = sorted(set().union(*[set(snap.keys()) for snap in matrix]))[:1]
    plt.figure(figsize=(12, 6))
    for node in node_ids:
        actual = [snap.get(node, 0) for snap in matrix]
        lowers = []
        uppers = []
        for snap in matrix:
            N = len(snap)
            N_v = snap.get(node, 0) * (N-1) if N > 1 else 0
            if N > 1:
                lower = N_v / N - 1 + N_n
                upper = N_v + N_n / N - 1 + N_n
            else:
                lower = upper = 0
            lowers.append(lower)
            uppers.append(upper)
        plt.plot(range(1, len(actual)+1), lowers, '-', color='red', label=f"Node {node} Lower Bound")
        plt.plot(range(1, len(actual)+1), uppers, '-', color='green', label=f"Node {node} Upper Bound")
        plt.plot(range(1, len(actual)+1), actual, ':', color='blue', label=f"Node {node} Centrality")
    plt.xlabel("Time Step")
    plt.ylabel("Degree Centrality")
    plt.title("Degree Centrality with Upper and Lower Bounds (1 Nodes)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Example usage after running your simulation:
N_n = 1
# or whatever value you use for new nodes per step

# For the last snapshot:
#lower_bounds, upper_bounds = degree_centrality_bounds(snapshots[-1], N_n)
#bins = calculate_bins_from_bounds(lower_bounds, upper_bounds, num_bins=5)
#labels = ["Very Low", "Low", "Medium", "High", "Very High"]

# Plot degree centrality with bounds for the last snapshot
plot_centrality_with_bounds(degree_matrix, N_n)


# ------------------------------------------------------------------------------------
# Output results to a file
# ------------------------------------------------------------------------------------

# Bin edges with labels
output_lines = []

output_lines.append("\nBin edges used for prediction:")
for i in range(len(bins) - 1):
    output_lines.append(f"{labels[i]}: [{bins[i]:.4f}, {bins[i+1]:.4f})")
output_lines.append(f"{labels[-1]}: [{bins[-2]:.4f}, {bins[-1]:.4f}]")

# Lower and upper bounds for each node (last snapshot)
#output_lines.append("\nLower and Upper Degree Centrality Bounds for each node (last snapshot):")
#for node in lower_bounds:
#    output_lines.append(f"Node {node}: Lower Bound = {lower_bounds[node]:.4f}, Upper Bound = {upper_bounds[node]:.4f}")

# Lower and upper bounds for node 0 at each time step
output_lines.append("\nLower and Upper Degree Centrality Bounds for node 0 at each time step:")
for t, snap in enumerate(snapshots):
    lower_bounds_t, upper_bounds_t = degree_centrality_bounds(snap, N_n)
    if 0 in lower_bounds_t and 0 in upper_bounds_t:
        output_lines.append(f"Time {t+1}: Lower Bound = {lower_bounds_t[0]:.4f}, Upper Bound = {upper_bounds_t[0]:.4f}")

# Write all output to a file
with open("centrality_bounds_output.txt", "w") as f:
    for line in output_lines:
        f.write(line + "\n")

# (Optional) Also print to console
for line in output_lines:
    print(line)

# Suppose you want to plot for the last time step:
time_step = len(degree_matrix) - 1
plot_actual_vs_predicted_bins_at_timestep(
    degree_matrix, bins, labels, time_step, degree_transition_matrix
)

animate_actual_vs_predicted_bins(degree_matrix, bins, labels, degree_transition_matrix, interval=500)

# ------------------------------------------------------------------------------------
# 3.2 Markov Chain and Transition Matrix k-th Order (5 Bins)
# ------------------------------------------------------------------------------------

def discretize_values(matrix, bins, labels):
    """
    Returns a dict: node_id -> [state1, state2, ...] for each node over time.
    """
    state_sequences = {}
    for node in set().union(*[snap.keys() for snap in matrix]):
        node_sequence = []
        for t in range(len(matrix)):
            value = matrix[t].get(node, 0.0)
            for i in range(len(bins) - 1):
                if bins[i] <= value < bins[i + 1]:
                    node_sequence.append(labels[i])
                    break
            else:
                node_sequence.append(labels[-1])
        state_sequences[node] = node_sequence
    return state_sequences

def compute_kth_order_state_sequences(state_sequences, k):
    """
    Converts a dict of state sequences into k-th order state tuples.
    Returns a list of tuples: [((s1, s2, ..., sk), next_state), ...]
    """
    kth_order_sequences = []
    for seq in state_sequences.values():
        for i in range(len(seq) - k):
            prev_states = tuple(seq[i:i+k])
            next_state = seq[i+k]
            kth_order_sequences.append((prev_states, next_state))
    return kth_order_sequences

def compute_kth_order_transition_matrix(kth_order_sequences, labels):
    """
    Computes the k-th order transition matrix.
    Returns a dictionary: {prev_states_tuple: {next_state: probability}}
    """
    from collections import defaultdict, Counter
    transition_counts = defaultdict(Counter)
    for prev_states, next_state in kth_order_sequences:
        transition_counts[prev_states][next_state] += 1

    transition_matrix = {}
    for prev_states, counter in transition_counts.items():
        total = sum(counter.values())
        transition_matrix[prev_states] = {state: counter[state]/total for state in labels}
    return transition_matrix

def predict_next_state_kth_order(current_states, transition_matrix, labels):
    """
    Predicts the next state given the current k states using the k-th order transition matrix.
    If unseen, returns the most common state.
    """
    if current_states in transition_matrix:
        probs = transition_matrix[current_states]
        return max(probs, key=probs.get)
    else:
        # Fallback: return the most common state
        from collections import Counter
        all_counts = Counter()
        for d in transition_matrix.values():
            all_counts.update(d)
        return all_counts.most_common(1)[0][0]

def plot_actual_vs_predicted_bins_at_timestep_kth_order(matrix, bins, labels, time_step, transition_matrix, k):
    """
    Plots actual vs predicted bins at a given time step using k-th order Markov chain.
    """
    import matplotlib.pyplot as plt
    state_sequences = discretize_values(matrix, bins, labels)
    actual = []
    predicted = []
    for seq in state_sequences.values():
        if len(seq) > time_step and time_step >= k:
            prev_states = tuple(seq[time_step-k:time_step])
            pred = predict_next_state_kth_order(prev_states, transition_matrix, labels)
            predicted.append(pred)
            actual.append(seq[time_step])
    plt.figure(figsize=(8,4))
    plt.hist([actual, predicted], label=['Actual', 'Predicted'], bins=np.arange(len(labels)+1)-0.5, rwidth=0.8)
    plt.xticks(range(len(labels)), labels)
    plt.legend()
    plt.title(f'k-th Order Markov Prediction at Timestep {time_step+1}')
    plt.show()

def animate_actual_vs_predicted_bins_kth_order(matrix, bins, labels, transition_matrix, k, interval=300):
    """
    Animates actual vs predicted bins over time using k-th order Markov chain.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    state_sequences = discretize_values(matrix, bins, labels)
    min_len = min(len(seq) for seq in state_sequences.values())
    fig, ax = plt.subplots(figsize=(8,4))

    def update(time_step):
        ax.clear()
        actual = []
        predicted = []
        for seq in state_sequences.values():
            if len(seq) > time_step and time_step >= k:
                prev_states = tuple(seq[time_step-k:time_step])
                pred = predict_next_state_kth_order(prev_states, transition_matrix, labels)
                predicted.append(pred)
                actual.append(seq[time_step])
        ax.hist([actual, predicted], label=['Actual', 'Predicted'], bins=np.arange(len(labels)+1)-0.5, rwidth=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_title(f'k-th Order Markov Prediction at Timestep {time_step+1}')

    ani = FuncAnimation(fig, update, frames=range(k, min_len), interval=interval, repeat=False)
    plt.show()

def kth_order_markov_prediction_accuracy(matrix, bins, labels, transition_matrix, k, centrality_name="Centrality"):
    """
    Computes and returns the prediction accuracy and confusion matrix for k-th order Markov chain.
    """
    state_sequences = discretize_values(matrix, bins, labels)
    correct = 0
    total = 0
    actual_list = []
    predicted_list = []
    
    for seq in state_sequences.values():
        for t in range(k, len(seq)):
            prev_states = tuple(seq[t-k:t])
            pred = predict_next_state_kth_order(prev_states, transition_matrix, labels)
            actual = seq[t]
            actual_list.append(actual)
            predicted_list.append(pred)
            if pred == actual:
                correct += 1
            total += 1
    
    accuracy = correct / total if total > 0 else 0
    print(f"{centrality_name} Prediction Accuracy: {accuracy:.2f} ({correct}/{total})")
    
    cm = confusion_matrix(actual_list, predicted_list, labels=labels)
    return accuracy, cm

# Example usage for k-th order Markov chain (e.g., k=2):
k = 2
bins = [0.00, 0.01, 0.02, 0.03, 0.04, 0.05]
labels = ["Very Low", "Low", "Medium", "High", "Very High"]

# Compute k-th order state sequences and transition matrices for all centralities
state_sequences_degree = discretize_values(degree_matrix, bins, labels)
kth_order_sequences_degree = compute_kth_order_state_sequences(state_sequences_degree, k)
kth_order_tm_degree = compute_kth_order_transition_matrix(kth_order_sequences_degree, labels)

state_sequences_between = discretize_values(betweenness_matrix, bins, labels)
kth_order_sequences_between = compute_kth_order_state_sequences(state_sequences_between, k)
kth_order_tm_between = compute_kth_order_transition_matrix(kth_order_sequences_between, labels)

state_sequences_close = discretize_values(closeness_matrix, bins, labels)
kth_order_sequences_close = compute_kth_order_state_sequences(state_sequences_close, k)
kth_order_tm_close = compute_kth_order_transition_matrix(kth_order_sequences_close, labels)

state_sequences_eigen = discretize_values(eigenvector_matrix, bins, labels)
kth_order_sequences_eigen = compute_kth_order_state_sequences(state_sequences_eigen, k)
kth_order_tm_eigen = compute_kth_order_transition_matrix(kth_order_sequences_eigen, labels)

# Get confusion matrices for all 4 centralities
print("\n" + "="*60)
print("K-TH ORDER MARKOV CHAIN PREDICTION RESULTS (k={})".format(k))
print("="*60)

degree_acc_k, degree_cm_k = kth_order_markov_prediction_accuracy(
    degree_matrix, bins, labels, kth_order_tm_degree, k, centrality_name="Degree Centrality"
)

between_acc_k, between_cm_k = kth_order_markov_prediction_accuracy(
    betweenness_matrix, bins, labels, kth_order_tm_between, k, centrality_name="Betweenness Centrality"
)

close_acc_k, close_cm_k = kth_order_markov_prediction_accuracy(
    closeness_matrix, bins, labels, kth_order_tm_close, k, centrality_name="Closeness Centrality"
)

eigen_acc_k, eigen_cm_k = kth_order_markov_prediction_accuracy(
    eigenvector_matrix, bins, labels, kth_order_tm_eigen, k, centrality_name="Eigenvector Centrality"
)

# Plot confusion matrices in one figure for k-th order
fig_cm_k, axes_cm_k = plt.subplots(2, 2, figsize=(15, 12))

# Degree Centrality
disp1_k = ConfusionMatrixDisplay(confusion_matrix=degree_cm_k, display_labels=labels)
disp1_k.plot(ax=axes_cm_k[0, 0], cmap='Blues')
axes_cm_k[0, 0].set_title(f"Degree Centrality (Accuracy: {degree_acc_k:.2f})")

# Betweenness Centrality
disp2_k = ConfusionMatrixDisplay(confusion_matrix=between_cm_k, display_labels=labels)
disp2_k.plot(ax=axes_cm_k[0, 1], cmap='Blues')
axes_cm_k[0, 1].set_title(f"Betweenness Centrality (Accuracy: {between_acc_k:.2f})")

# Closeness Centrality
disp3_k = ConfusionMatrixDisplay(confusion_matrix=close_cm_k, display_labels=labels)
disp3_k.plot(ax=axes_cm_k[1, 0], cmap='Blues')
axes_cm_k[1, 0].set_title(f"Closeness Centrality (Accuracy: {close_acc_k:.2f})")

# Eigenvector Centrality
disp4_k = ConfusionMatrixDisplay(confusion_matrix=eigen_cm_k, display_labels=labels)
disp4_k.plot(ax=axes_cm_k[1, 1], cmap='Blues')
axes_cm_k[1, 1].set_title(f"Eigenvector Centrality (Accuracy: {eigen_acc_k:.2f})")

fig_cm_k.suptitle(f"K-th Order Markov Chain Confusion Matrices (k={k})", fontsize=16)
plt.tight_layout()
plt.show()

def plot_betweenness_centrality_bounds(G):
    """
    Plots the betweenness centrality, lower bound, and upper bound for all nodes in G.
    """
    import matplotlib.pyplot as plt
    bc = nx.betweenness_centrality(G)
    lower_bounds, upper_bounds = betweenness_centrality_bounds(G)
    nodes = list(G.nodes())
    plt.figure(figsize=(10, 5))
    plt.plot(nodes, [bc[n] for n in nodes], 'o-', label='Betweenness Centrality')
    plt.plot(nodes, [lower_bounds[n] for n in nodes], 'r--', label='Lower Bound')
    plt.plot(nodes, [upper_bounds[n] for n in nodes], 'g--', label='Upper Bound')
    plt.xlabel('Node')
    plt.ylabel('Betweenness Centrality')
    plt.title('Betweenness Centrality and Its Bounds')
    plt.legend()
    plt.show()

# Example usage:
plot_betweenness_centrality_bounds(snapshots[-1])  # Use the last snapshot graph
# Plot the degree centrality matrix as a heatmap
plt.figure(figsize=(12, 6))
df_degree = pd.DataFrame(degree_matrix).fillna(0)
sns.heatmap(df_degree.T, cmap="Blues", annot=False, cbar=True)
plt.title("Degree Centrality Matrix Over Time")
plt.xlabel("Time Step")
plt.ylabel("Node ID")
plt.tight_layout()
plt.show()

# Plot the betweenness centrality matrix as a heatmap
plt.figure(figsize=(12, 6))
df_betweenness = pd.DataFrame(betweenness_matrix).fillna(0)
sns.heatmap(df_betweenness.T, cmap="Purples", annot=False, cbar=True)
plt.title("Betweenness Centrality Matrix Over Time")
plt.xlabel("Time Step")
plt.ylabel("Node ID")
plt.tight_layout()
plt.show()

