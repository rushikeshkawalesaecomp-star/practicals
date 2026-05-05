from multiprocessing import Pool, Manager, cpu_count

class Graph:
    def __init__(self, vertices):
        self.V = vertices
        self.graph = {i: [] for i in range(vertices)}

    # Undirected Edge
    def add_edge(self, u, v):
        self.graph[u].append(v)
        self.graph[v].append(u)

    # ---------------------------
    # Parallel BFS
    # ---------------------------
    def parallel_bfs(self, start):
        manager = Manager()
        visited = manager.list([start])
        queue = [start]

        print("Parallel BFS Traversal:")

        while queue:
            print(*queue, end=" ")

            args = [(node, self.graph, visited) for node in queue]

            with Pool(cpu_count()) as pool:
                results = pool.map(bfs_worker, args)

            next_level = []

            for neighbours in results:
                for n in neighbours:
                    if n not in visited:
                        visited.append(n)
                        next_level.append(n)

            queue = next_level

        print()

    # ---------------------------
    # Parallel DFS (Semi-parallel)
    # ---------------------------
    def parallel_dfs(self, start):
        manager = Manager()
        visited = manager.list()

        print("Parallel DFS Traversal:")
        result = dfs_worker((start, self.graph, visited))
        print(*result)


# ---------------------------
# BFS Worker Function
# ---------------------------
def bfs_worker(args):
    node, graph, visited = args
    neighbours = []

    for neighbour in graph[node]:
        if neighbour not in visited:
            neighbours.append(neighbour)

    return neighbours


# ---------------------------
# DFS Worker Function
# ---------------------------
def dfs_worker(args):
    node, graph, visited = args

    if node in visited:
        return []

    visited.append(node)
    output = [node]

    for neighbour in graph[node]:
        if neighbour not in visited:
            output.extend(dfs_worker((neighbour, graph, visited)))

    return output


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    g = Graph(7)

    g.add_edge(0, 1)
    g.add_edge(0, 2)
    g.add_edge(1, 3)
    g.add_edge(1, 4)
    g.add_edge(2, 5)
    g.add_edge(2, 6)

    g.parallel_bfs(0)
    g.parallel_dfs(0)