"""Share the first part of two trunk routes without introducing a cut edge."""
from itertools import combinations, pairwise, product
from math import dist

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist


def _norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def _edge(i, j):
    return (i, j) if i < j else (j, i)


def _core(graph, n):
    core = graph.copy()
    ends = [v for v in core if v >= n and core.degree(v) == 1]
    while ends:
        v = ends.pop()
        u = next(iter(core[v]))
        core.remove_node(v)
        if u >= n and core.degree(u) == 1:
            ends.append(u)
    return core


def _rays(points):
    """Find the shortest three-arm tree on each ray inside an angular wedge."""
    origin = points[0]
    arms = points[1:] - origin
    lengths = _norm(arms)
    if lengths.min() < .003:
        return None
    u, v = arms / lengths[:, None]
    if u @ v <= -.5:
        return None
    rays = np.linspace(u, v, 27)
    rays /= _norm(rays)[:, None]
    proj = rays @ arms.T
    side2 = np.maximum(lengths**2 - proj**2, 1.e-18)
    lo = np.zeros(len(rays))
    hi = np.full(len(rays), lengths.max())
    # The derivative of stem + both arms increases monotonically on a ray.
    for _ in range(19):
        mid = (lo + hi) * .5
        dx = proj - mid[:, None]
        downhill = (dx / np.sqrt(dx**2 + side2)).sum(axis=1) > 1.
        lo = np.where(downhill, mid, lo)
        hi = np.where(downhill, hi, mid)
    fractions = np.geomspace(.0005, 1., 36)
    steps = (rays * lo[:, None])[:, None] * fractions[None, :, None]
    forks = origin + steps.reshape(-1, 2)
    legs = _norm(forks[:, None] - points)
    benefit = lengths.sum() - legs.sum(axis=1)
    valid = ((benefit > .0005) & (legs.min(axis=1) > .0005)
             & (np.abs(forks) <= 30.).all(axis=1))
    if not valid.any():
        return None
    return forks[valid], legs[valid], benefit[valid]


def _hits(homes, p, q, radius):
    """Distance to a segment, with leading dimensions for many alternatives."""
    dx, dy = np.moveaxis(homes - p[..., None, :], -1, 0)
    ax, ay = np.moveaxis(q - p, -1, 0)[..., None]
    t = np.clip((dx*ax + dy*ay) / np.maximum(ax*ax + ay*ay, 1.e-20), 0., 1.)
    return (dx - ax*t)**2 + (dy - ay*t)**2 <= radius**2


def _trips(xy, links, n):
    a, b = np.asarray(links, int).reshape(-1, 2).T
    graph = csr_matrix((_norm(xy[a] - xy[b]), (a, b)), shape=(len(xy), len(xy)))
    return dijkstra(graph, indices=np.arange(n), directed=False)


def _weights(peaks, homes, population):
    n = len(peaks)
    a, b = np.triu_indices(n, 1)
    inv = 1. / _norm(peaks[a] - peaks[b])
    demand = (cdist(peaks, homes) < 3.) @ population / max(population.sum(), 1.)
    w = np.sqrt(np.maximum(demand, 1.e-8))
    order = np.argsort(_norm(peaks), kind='stable')
    k = max(2, 2*n//3)
    groups = [np.ones_like(inv), w[a]*w[b]]
    for ids in (order[:k], order[-k:]):
        groups.append(np.isin(a, ids) & np.isin(b, ids))
    matrix = np.asarray(groups)
    return a, b, inv, (matrix / matrix.sum(axis=1, keepdims=True)).T


def _subset_bound(delta, a, b, n):
    """Upper bound on the mean detour increase for ANY set of >= k peaks.

    For each member the mean towards the rest is at most its largest k-1
    entries averaged. Average the largest k such row bounds. Adding h_i-h_j
    to each directed pair leaves every subset mean unchanged, so a second
    bound after balancing rows can safely tighten the first one.
    """
    k = max(2, n//3)
    scores = np.full((len(delta), n, n), -np.inf)
    scores[:, a, b] = scores[:, b, a] = delta

    def bound(matrix):
        rows = np.partition(matrix, n-k+1, axis=2)[:, :, n-k+1:].mean(axis=2)
        highest = np.partition(rows, n-k, axis=1)[:, n-k:].mean(axis=1)
        return rows, highest

    rows, upper = bound(scores)
    # A frequently chosen destination may dominate most row maxima. Its
    # contribution is then counted back to the same set on the origin side.
    h = .5 * rows
    _, balanced = bound(scores + h[:, :, None] - h[:, None, :])
    return np.minimum(upper, balanced)


def _acceptable(legs, endpoints, fixed, baseline, weights):
    """Compute exact trips via the new star or entirely in the unaffected graph."""
    a, b, inv, groups = weights
    best = fixed[a, b]
    cost = fixed[:, endpoints]
    for start in range(0, len(legs), 48):
        leg = legs[start:start+48]
        via = (leg[:, None] + cost).min(axis=2)
        delta = (np.minimum(best, via[:, a] + via[:, b]) - baseline[a, b]) * inv
        legal = ((delta.max(axis=1) <= .05)
                 & (delta @ groups <= [.0025, .0025, .003, .003]).all(axis=1))
        eligible = np.flatnonzero(legal)
        if len(eligible):
            safe = _subset_bound(delta[eligible], a, b, len(baseline)) <= .0098
            if safe.any():
                return start + int(eligible[safe.argmax()])
    return None


def _arms(graph, n, root, neighbor, depth):
    """Possible arm prefixes. Never skip a peak or any other attachment."""
    path = [root, neighbor]
    while len(path) <= depth + 1:
        yield tuple(path)
        v = path[-1]
        if v < n or graph.degree(v) != 2:
            return
        nxt = next(i for i in graph[v] if i != path[-2])
        if nxt in path:
            return
        path.append(nxt)


def _proposals(xy, graph, core, n, depth):
    proposed = []
    for root in sorted(core):
        if core.degree(root) < 3:
            continue
        for left, right in combinations(sorted(core[root]), 2):
            for arm, leg in product(_arms(graph, n, root, left, depth),
                                    _arms(graph, n, root, right, depth)):
                if set(arm).intersection(leg[1:]):
                    continue
                points = xy[[root, arm[-1], leg[-1]]]
                rays = _rays(points)
                if rays is None:
                    continue
                old = np.array([sum(dist(xy[i], xy[j]) for i, j in pairwise(p))
                                for p in (arm, leg)])
                potential = old.sum() - rays[1].sum(axis=1).min()
                proposed.append((-float(potential), arm, leg))
    return sorted(proposed)[:600]


def _search(city, network, depth):
    n = len(city['peaks'])
    if n < 3 or network['peaks'] != list(range(n)) or not network['links']:
        return network
    xy = np.asarray(network['nodes'], float)
    if len(xy) > 3000 or len(network['links']) > 4500:
        return network
    people = np.asarray(city['people'], float).reshape(-1, 3)
    homes = people[:, :2]
    links = sorted(_edge(*edge) for edge in network['links'])
    graph = nx.Graph(links)
    if len(graph) != len(xy) or not nx.is_connected(graph):
        return network
    core = _core(graph, n)
    candidates = _proposals(xy, graph, core, n, depth)
    if not candidates:
        return network

    # Only a proved alternative route may replace a pair of old links.
    # Contract the new stem and suppress degree-two bends to recover the
    # old topology. All other edges retain their previous bridge status.
    bridges = {_edge(i, j) for i, j in nx.bridges(core)}
    km = sum(dist(xy[i], xy[j]) for i, j in links)
    exposed = sum(dist(xy[i], xy[j]) for i, j in sorted(bridges))
    limit = exposed / km + .0003
    baseline = _trips(xy, links, n)[:, :n]
    weights = _weights(xy[:n], homes, people[:, 2])
    hits = {(i, j): _hits(homes, xy[i], xy[j], .9985) for i, j in links}
    reached = {(i, j): _hits(homes, xy[i], xy[j], 1.00000001) for i, j in links}
    counts = np.sum(list(hits.values()), axis=0)
    original_size = len(xy)
    for _, arm, leg in candidates:
        root, left, right = arm[0], arm[-1], leg[-1]
        removed = [_edge(i, j) for path in (arm, leg) for i, j in pairwise(path)]
        if any(e not in hits for e in removed):
            continue
        fixed_links = [e for e in links if e not in removed]
        fixed_graph = nx.Graph(fixed_links)
        rest = nx.node_connected_component(fixed_graph, root)
        if left not in rest and right not in rest:
            continue
        ends = [root, left, right]
        points = xy[ends]
        forks, legs, _ = _rays(points)
        old = np.array([sum(dist(xy[i], xy[j]) for i, j in pairwise(path))
                        for path in (arm, leg)])
        saving = old.sum() - legs.sum(axis=1)
        cuts = np.array([_edge(root, path[1]) in bridges for path in (arm, leg)])
        cut_delta = (legs[:, 1:] - old) @ cuts
        attainable = (cut_delta <= 1.e-10) & (exposed + cut_delta <= (km - saving) * limit)
        # Every household previously within a kilometre must have a witness
        # inside a slightly smaller disk after any edit to its track.
        changed = np.any([reached[e] for e in removed], axis=0)
        critical = homes[changed & (counts == np.sum([hits[e] for e in removed], axis=0))]
        if len(critical):
            good = np.zeros((len(forks), len(critical)), bool)
            for point in points:
                good |= _hits(critical, point, forks, .9985)
            attainable &= good.all(axis=1)
        ids = np.flatnonzero(attainable)
        ids = ids[np.argsort(-saving[ids], kind='stable')]
        if not len(ids):
            continue
        fixed = _trips(xy, fixed_links, n)
        which = _acceptable(legs[ids], ends, fixed, baseline, weights)
        if which is None:
            continue
        k = ids[which]
        fork = forks[k]
        if _norm(xy - fork).min() < 1.e-7:
            continue
        index = len(xy)
        xy = np.vstack((xy, fork))
        km -= saving[k]
        exposed += cut_delta[k]
        for e in removed:
            counts -= hits.pop(e)
        links = fixed_links
        for u in ends:
            edge = (u, index)
            links.append(edge)
            hits[edge] = _hits(homes, xy[u], fork, .9985)
            counts += hits[edge]
    if len(xy) == original_size:
        return network
    # Only interior bends of the selected arms can be unused. In particular
    # the pinned prefix survives this stable relabelling exactly.
    used = sorted({i for e in links for i in e})
    ids = {i: j for j, i in enumerate(used)}
    return {'nodes': xy[used].tolist(), 'links': [[ids[a], ids[b]] for a, b in sorted(links)],
            'peaks': list(range(n))}


def _length(network):
    xy = network['nodes']
    return sum(dist(xy[i], xy[j]) for i, j in network['links'])


def improve(city, network):
    """Return the shorter feasible sweep, with the original as fallback."""
    direct = _search(city, network, 1)
    extended = _search(city, network, 5)
    return min((network, direct, extended), key=_length)
