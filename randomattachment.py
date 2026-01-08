import networkx as nx
import random
import pandas as pd


class DynamicNetworkSimulation:
    def __init__(
        self,
        initial_nodes: int = 5,
        max_nodes: int = 20,
        edge_probability: float = 0.5,
        seed: int = 1,
    ):
        random.seed(seed)
        self.initial_nodes = initial_nodes
        self.max_nodes = max_nodes
        self.edge_probability = edge_probability

        self.graph = self._create_initial_graph()
        self.degree_history = []
        self.betweenness_history = []
        self.closeness_history = []
        self.eigenvector_history = []

    def _create_initial_graph(self) -> nx.Graph:
        """Initial Erdős–Rényi graph."""
        return nx.erdos_renyi_graph(
            n=self.initial_nodes,
            p=self.edge_probability,
            seed=1
        )

    def _add_random_node(self):
        """Add one node with random attachment."""
        new_node = self.graph.number_of_nodes()
        existing_nodes = list(self.graph.nodes())

        m = min(random.randint(1, 3), len(existing_nodes))
        targets = random.sample(existing_nodes, m)

        self.graph.add_node(new_node)
        for t in targets:
            self.graph.add_edge(new_node, t)

    def _compute_centralities(self):
        """Compute standard centrality measures."""
        degree = nx.degree_centrality(self.graph)
        betweenness = nx.betweenness_centrality(self.graph)
        closeness = nx.closeness_centrality(self.graph)

        try:
            eigenvector = nx.eigenvector_centrality(self.graph, max_iter=500)
        except nx.PowerIterationFailedConvergence:
            eigenvector = {n: 0.0 for n in self.graph.nodes()}

        return degree, betweenness, closeness, eigenvector

    def run(self):
        """Run the dynamic simulation."""
        while self.graph.number_of_nodes() <= self.max_nodes:
            dc, bc, cc, ec = self._compute_centralities()

            self.degree_history.append(dc)
            self.betweenness_history.append(bc)
            self.closeness_history.append(cc)
            self.eigenvector_history.append(ec)

            if self.graph.number_of_nodes() == self.max_nodes:
                break

            self._add_random_node()

    @staticmethod
    def print_centrality_matrix(matrix, name: str):
        """Print centrality values as a matrix."""
        df = pd.DataFrame(matrix).fillna(0.0)
        print("\n" + "=" * 60)
        print(f"{name} Centrality Matrix (rows = time, cols = nodes)")
        print("=" * 60)
        print(df.round(4).to_string())
        print("=" * 60)


def main():
    simulation = DynamicNetworkSimulation(
        initial_nodes=5,
        max_nodes=20,
        edge_probability=0.5,
        seed=42
    )

    simulation.run()

    simulation.print_centrality_matrix(
        simulation.degree_history,
        "Degree"
    )

    simulation.print_centrality_matrix(
        simulation.betweenness_history,
        "Betweenness"
    )

    simulation.print_centrality_matrix(
        simulation.closeness_history,
        "Closeness"
    )

    simulation.print_centrality_matrix(
        simulation.eigenvector_history,
        "Eigenvector"
    )


if __name__ == "__main__":
    main()
