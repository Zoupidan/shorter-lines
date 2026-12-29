"""Make a short network of loops whose long trips stay close to straight."""
from random import Random

import numpy as np
from scipy.sparse.csgraph import floyd_warshall
from scipy.spatial.distance import cdist


def edge(i, j):
    return (i, j) if i < j else (j, i)


def tour(d, start):
    """Cheapest insertion followed by uncrossing and 2-opt."""
    n = len(d)
    path = [start, int(d[start].argmax())]
    pending = sorted(set(range(n)) - set(path))
    while pending:
        a, b = path, path[1:] + path[:1]
        cost = d[np.ix_(a, pending)] + d[np.ix_(b, pending)] - d[a, b, None]
        i, j = divmod(int(cost.argmin()), len(pending))
        path.insert(i + 1, pending.pop(j))
    for _ in range(3*n):
        a, b = path, path[1:] + path[:1]
        links = d[a, b]
        cost = d[np.ix_(a, a)] + d[np.ix_(b, b)] - links[:, None] - links
        i, j = divmod(int(np.triu(cost, 2).argmin()), n)
        if i >= j or cost[i, j] > -1e-8:
            break
        path[i+1:j+1] = path[i+1:j+1][::-1]
    return {edge(i, j) for i, j in zip(path, path[1:] + path[:1])}


def vulnerable(adj, cost):
    """Total length of bridges between peaks. A disconnected graph is inadmissible."""
    stamp = [0] * len(adj)
    clock = 0
    exposed = 0.

    def visit(i, parent):
        nonlocal clock, exposed
        clock += 1
        low = stamp[i] = clock
        for j in adj[i]:
            if j == parent:
                continue
            back = stamp[j]
            if not back:
                back = visit(j, i)
                if back > stamp[i]:
                    exposed += cost[i][j]
            if back < low:
                low = back
        return low

    visit(0, -1)
    return exposed if clock == len(adj) else float('inf')


def service_limits(local):
    # A second way out is most valuable in the busy part of the network.
    # A typical catchment of 50k halves the maximum allowance for branch lines.
    risk = .19 / (1.0 + (np.median(local) / 50000.)**2.5)
    return risk, 1.31 + .32*risk


def route_cost(peaks, people, distances, d, price):
    """Estimate how much extra track a straight link would save in feeders."""
    keep = distances.min(axis=0) > 1.
    points = people[keep, :2]
    mass = people[keep, 2] / people[:, 2].sum()
    discount = np.zeros_like(d)
    # Price a link by the population along it, without crediting the end stops.
    for i, a in enumerate(peaks):
        for j in range(i):
            if d[i, j] > 20:
                continue
            direction = (peaks[j]-a)/d[i, j]
            delta = points - a
            along = delta @ direction
            across = delta @ np.array([direction[1], -direction[0]])
            hit = (along > 0) & (along < d[i, j]) & (np.abs(across) < 1.1)
            discount[i, j] = discount[j, i] = min(.5*d[i, j], price * mass[hit].sum())
    return (d - discount).tolist()


def build(peaks, people, seed=4701, price=215., headroom=0.):
    """Trade shortcuts against track and estimate the demand for each corridor."""
    n = len(peaks)
    if n < 3:
        return [(0, 1)] if n == 2 else []
    d = cdist(peaks, peaks)
    cost = d.tolist()
    near = [list(map(int, line[1:min(n, 10)])) for line in np.argsort(d, kind='stable')]
    inverse = 1.0 / (d + np.eye(n))
    distances = cdist(peaks, people[:, :2])
    local = (distances <= 3.0) @ people[:, 2]
    risk, target = service_limits(local)
    target += headroom
    prices = route_cost(peaks, people, distances, d, price)
    weight = 0.55 + 0.45 * np.sqrt(local / max(1.0, local.mean()))
    pairs = np.outer(weight, weight)
    np.fill_diagonal(pairs, 0.0)
    avg = inverse / (n * (n - 1))
    dense = inverse * pairs / pairs.sum()
    rng = Random(seed)
    starts = rng.sample(range(n), min(n, 12))
    cycles = [tour(d, start) for start in starts]
    edges = min(cycles, key=lambda e: sum(cost[i][j] for i, j in sorted(e)))
    length = sum(cost[i][j] for i, j in sorted(edges))
    scale = length/n
    adj = [set() for _ in range(n)]
    matrix = np.zeros_like(d)

    def put(e):
        i, j = e
        adj[i].add(j)
        adj[j].add(i)
        matrix[i, j] = matrix[j, i] = cost[i][j]

    def take(e):
        i, j = e
        adj[i].remove(j)
        adj[j].remove(i)
        matrix[i, j] = matrix[j, i] = 0

    for e in sorted(edges):
        put(e)

    def metric():
        distances = floyd_warshall(matrix, directed=False)
        return max(float((distances * avg).sum()), float((distances * dense).sum()))

    # Add the shortcut which saves the most relative travel per new kilometre.
    candidates = sorted({edge(i, j) for i in range(n) for j in near[i]} - edges)
    while metric() > 1.283 and candidates:
        dist = floyd_warshall(matrix, directed=False)
        values = []
        for i, j in candidates:
            via = dist[:, i, None] + dist[j, :] + cost[i][j]
            saving = np.maximum(0.0, dist - via)
            values.append(float((saving * (avg + dense)).sum()) / cost[i][j])
        e = candidates.pop(int(np.argmax(values)))
        edges.add(e)
        put(e)
        length += cost[e[0]][e[1]]

    # Occasional uphill moves let a long chord migrate or a loop split in two.
    # Save the cheapest feasible network, separately from the annealing state.
    ordered = sorted(edges)
    price = sum(prices[i][j] for i, j in ordered)
    best, best_price = ordered[:], price

    def energy(value, stretch, fraction):
        return value/scale + n*(.09*stretch + 3.8*max(0., stretch-target)
                                + 2.2*max(0., fraction-risk))

    current = energy(price, metric(), 0.)
    cycles = 6 if seed == 4701 else 4
    steps = 300 * cycles * n
    for step in range(steps):
        x = rng.random()
        a, b = rng.choice(ordered)
        if rng.random() < .5:
            a, b = b, a
        remove, add = [edge(a, b)], []
        if x < .16:
            remove = []
            add = [edge(a, rng.choice(near[a]))]
        elif x < .40:
            pass
        elif x < .75:
            add = [edge(a, rng.choice(near[a]))]
        else:
            c = rng.choice(near[a])
            f = rng.choice(sorted(adj[c]))
            if len({a, b, c, f}) != 4:
                continue
            remove.append(edge(c, f))
            add = [edge(a, c), edge(b, f)]
        if any(e in edges for e in add):
            continue
        new_length = length + sum(cost[i][j] for i, j in add) - sum(cost[i][j] for i, j in remove)
        new_price = price + sum(prices[i][j] for i, j in add) - sum(prices[i][j] for i, j in remove)
        for e in remove:
            take(e)
        for e in add:
            put(e)
        fraction = vulnerable(adj, cost) / new_length
        if fraction < risk + .07:
            stretch = metric()
            new = energy(new_price, stretch, fraction)
            temperature = .32 * (.025 ** ((step*cycles / steps) % 1))
            if stretch <= target and fraction <= risk and new_price < best_price - 1e-7:
                best, best_price = sorted((edges - set(remove)) | set(add)), new_price
            if new <= current or rng.random() < np.exp((current-new)/temperature):
                length, price, current = new_length, new_price, new
                edges.difference_update(remove)
                edges.update(add)
                ordered = sorted(edges)
                continue
        for e in add:
            take(e)
        for e in remove:
            put(e)
    return best
