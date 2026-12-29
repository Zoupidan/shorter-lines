"""Shorten a railway by sharing acute forks and routing through walking disks."""
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist


def _length(x):
    return np.hypot(x[:, 0], x[:, 1])


def _customers(x, links, homes, peaks):
    """Keep a visit to every served cell, in projection order along its track."""
    a, b = x[links.T]
    u, v = (b - a).T
    den = np.maximum(u*u + v*v, 1.e-18)
    visits = []
    for start in range(0, len(homes), 256):
        p = homes[start:start+256]
        dx, dy = p[:, 0, None]-a[:, 0], p[:, 1, None]-a[:, 1]
        t = np.clip((dx*u+dy*v)/den, 0., 1.)
        gap = (dx-t*u)**2 + (dy-t*v)**2
        edge = gap.argmin(axis=1)
        keep = (gap[np.arange(len(p)), edge] <= 1.0000001) & (cdist(p, peaks).min(1) > .998)
        for k in np.flatnonzero(keep):
            visits.append((int(edge[k]), float(t[k, edge[k]]), start+k))
    return sorted(visits)


def _forks(x, links, pins):
    """Split a tight pair at a fixed or high-degree junction. A zero-length
    common stem starts feasible and can open only if the fit favours it.
    """
    adjacent = [[] for _ in x]
    for k, (a, b) in enumerate(links):
        adjacent[a].append((k, 0, b))
        adjacent[b].append((k, 1, a))
    points, edges = list(x), links.tolist()
    for i, ends in enumerate(adjacent):
        if len(ends) < (3 if i in pins else 4):
            continue
        vec = x[[item[2] for item in ends]]-x[i]
        unit = vec/np.maximum(1.e-12, _length(vec))[:, None]
        cos = np.triu(unit @ unit.T, 1) - 2*np.tri(len(ends))
        p, q = divmod(int(cos.argmax()), len(ends))
        if cos[p, q] < -.42:
            continue
        for j in (p, q):
            k, side, _ = ends[j]
            edges[k][side] = len(points)
        edges.append([i, len(points)])
        points.append(x[i])
    return np.array(points), np.array(edges)


def _bridges(size, edges, pins):
    graph = nx.Graph()
    graph.add_nodes_from(range(size))
    graph.add_edges_from(edges.tolist())
    # Feeders whose loss cannot isolate a peak are allowed to be trees.
    todo = [i for i in graph if i not in pins and len(graph[i]) == 1]
    while todo:
        i = todo.pop()
        j = next(iter(graph[i]))
        graph.remove_node(i)
        if j not in pins and len(graph[j]) == 1:
            todo.append(j)
    cuts = {tuple(sorted(pair)) for pair in nx.bridges(graph)}
    return np.array([tuple(sorted(pair)) in cuts for pair in edges])


def _paths(n, edges, length, pins, weights, flow=False):
    rail = csr_matrix((np.maximum(length, 1.e-10), edges.T), shape=(n, n))
    d, pred = dijkstra(rail, directed=False, indices=pins, return_predecessors=True)
    trips = d[:, pins]
    if not flow:
        return trips
    # First derivative of mean journey stretch along the current shortest paths.
    use = np.zeros((n, n))
    for s in range(len(pins)):
        demand = np.zeros(n)
        demand[pins] = weights[s]
        for i in np.argsort(-d[s], kind='stable'):
            j = pred[s, i]
            if j >= 0:
                use[i, j] += demand[i]
                demand[j] += demand[i]
    a, b = edges.T
    return trips, use[a, b]+use[b, a]


def _chains(x, edges, visits, homes):
    # Each disk has its own free vertex, even at a shared original projection.
    # The contacts may slide along the route independently during the solve.
    owners, t, cells = (np.asarray(col) for col in zip(*visits))
    a, b = x[edges[owners].T]
    start = np.vstack((x, a+(b-a)*t[:, None]))
    offsets = np.r_[0, np.cumsum(np.bincount(owners, minlength=len(edges)))]
    chains = [[i, *range(len(x)+l, len(x)+r), j]
              for (i, j), l, r in zip(edges, offsets, offsets[1:])]
    expanded = np.array([(u, v) for chain in chains for u, v in zip(chain, chain[1:])])
    tag = np.repeat(np.arange(len(edges)), np.diff(offsets)+1)
    return start, expanded, tag, homes[cells], chains


def _fit(start, expanded, tag, centers, pins, costs):
    """Split the convex fit into edge shrinkage and walking-disk projections."""
    m, n = len(expanded), len(start)
    incidence = csr_matrix((np.tile([1., -1.], m), expanded.ravel(), np.arange(0, 2*m+1, 2)),
                           shape=(m, n))
    free = np.ones(n, bool)
    free[pins] = False
    a = incidence[:, free]
    fixed = incidence[:, pins] @ start[pins]
    at = a.T.tocsr()
    h = len(centers)
    penalty = np.zeros(free.sum())
    penalty[-h:] = 1.
    solve = splu((at @ a + diags(penalty)).tocsc()).solve
    for cost in costs:
        pos = start.copy()
        delta = incidence @ pos
        visit = pos[-h:].copy()
        ue, uv = np.zeros_like(delta), np.zeros_like(visit)
        threshold = .14 * cost[tag]
        for step in range(360):
            rhs = at @ (delta-ue-fixed)
            rhs[-h:] += visit-uv
            pos[free] = solve(rhs)
            y = 1.6*(incidence @ pos)-.6*delta + ue
            delta = y * np.maximum(0., 1.-threshold/np.maximum(_length(y), 1.e-15))[:, None]
            ue = y-delta
            z = 1.6*pos[-h:]-.6*visit+uv-centers
            uv = z * np.maximum(0., 1.-.9979/np.maximum(_length(z), 1.e-15))[:, None]
            visit = centers+(z-uv)
            if step in (29, 99, 199, 359):
                candidate = pos.copy()
                candidate[-h:] = visit
                yield np.clip(candidate, -30., 30.)


def _pack(pos, chains, pins):
    # Remove redundant almost-collinear visits. Every discarded visit stays
    # within 0.4 m of the chord, leaving some slack in the 1 km walking limit.
    coords, index, links = [], {}, set()

    def node(i):
        key = tuple(np.round(pos[i], 8))
        if key not in index:
            index[key] = len(coords)
            coords.append(pos[i].tolist())
        return index[key]

    peaks = [node(i) for i in pins]
    for chain in chains:
        todo = [(0, len(chain)-1)]
        while todo:
            i, j = todo.pop()
            if j > i+1:
                a, b = pos[chain[i]], pos[chain[j]]
                v = b-a
                p = pos[chain[i+1:j]]-a
                t = np.clip((p @ v)/max(v @ v, 1.e-18), 0., 1.)
                gap = _length(p-t[:, None]*v)
                k = gap.argmax()
                if gap[k] > .0004:
                    mid = i+1+int(k)
                    todo.extend(((mid, j), (i, mid)))
                    continue
            a, b = node(chain[i]), node(chain[j])
            if a != b:
                links.add(tuple(sorted((a, b))))
    return dict(nodes=coords, links=[list(e) for e in sorted(links)], peaks=peaks)


def improve(city, network):
    """Return a shorter feasible candidate or the original network. No I/O."""
    if len(network['peaks']) < 2 or not network['links'] or not len(city['people']):
        return network
    pins = np.array(network['peaks'], int)
    x = np.asarray(network['nodes'], float)
    edges = np.asarray(network['links'], int)
    peaks = np.asarray(city['peaks'], float)
    people = np.asarray(city['people'], float)
    homes = people[:, :2]
    visits = _customers(x, edges, homes, peaks)
    if not visits:
        return network
    n = len(pins)
    inverse = 1./np.maximum(cdist(peaks, peaks), 1.e-10)
    np.fill_diagonal(inverse, 0.)
    avg = inverse/(n*(n-1))
    pressure = np.sqrt(np.maximum(1.e-8, (cdist(peaks, homes) < 3.) @ people[:, 2]/people[:, 2].sum()))
    density = np.outer(pressure, pressure)
    np.fill_diagonal(density, 0.)
    dense = inverse*density/density.sum()
    pinset = set(pins)
    best, output = _length(x[edges[:, 0]]-x[edges[:, 1]]).sum(), network
    for points, skeleton in ((x, edges), _forks(x, edges, pinset)):
        size = len(points)
        if skeleton is not edges and size == len(x):
            continue
        vulnerable = _bridges(size, skeleton, pinset)
        length = _length(points[skeleton[:, 0]]-points[skeleton[:, 1]])
        old, use = _paths(size, skeleton, length, pins, .6*avg+.4*dense, True)
        if skeleton is edges:
            baseline = old
            exposure = length[vulnerable].sum()/best
        elif exposure < 1.e-10 and vulnerable.any():
            # Preserve a second way out in networks without exposed track.
            continue
        start, expanded, tag, centers, chains = _chains(points, skeleton, visits, homes)
        a, b = expanded.T
        costs = [1. + rate*use + .32*vulnerable for rate in (30., 125., 360., 950.)]
        # A partial move can stay below the journey limits when a full one
        # cannot. Both endpoints of the interpolation must satisfy every disk.
        origin = start.copy()
        gap = origin[-len(centers):]-centers
        origin[-len(centers):] = centers+gap*np.minimum(1., .9979/np.maximum(_length(gap), 1.e-15))[:, None]
        for goal in _fit(start, expanded, tag, centers, pins, costs):
            for fraction in (1., .72, .48, .30, .16, .08):
                pos = goal if fraction == 1. else origin+fraction*(goal-origin)
                km = np.bincount(tag, weights=_length(pos[a]-pos[b]))
                total = km.sum()
                if total >= best-1.e-5 or km[vulnerable].sum() > total*(exposure+.0024):
                    continue
                delta = _paths(size, skeleton, km, pins, None) - baseline
                if ((delta*avg).sum() > .0058 or (delta*dense).sum() > .0068
                        or (delta*inverse).max() > .12):
                    continue
                best, output = total, (pos, chains)
    if output is network:
        return network
    candidate = _pack(*output, pins)
    # Collapsing coincident vertices can alter the bridge denominator.
    final = np.asarray(candidate['nodes'])
    links = np.asarray(candidate['links'])
    lengths = _length(final[links[:, 0]]-final[links[:, 1]])
    cuts = _bridges(len(final), links, set(candidate['peaks']))
    if (exposure < 1.e-10 and cuts.any()) or lengths[cuts].sum() > lengths.sum()*(exposure+.0025):
        return network
    return candidate
