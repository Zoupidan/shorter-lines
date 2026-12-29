"""Exchange inefficient branches and bends for cheaper neighbourhood service."""
from math import dist

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _norm(x):
    return np.sqrt((x*x).sum(axis=-1))


def _served(a, b, points):
    axis = b-a
    t = np.clip(((points-a)*axis).sum(axis=-1) /
                np.maximum(1.e-20, (axis*axis).sum(axis=-1)), 0., 1.)
    # Even a segment just under 100 m long has samples at both ends.
    return _norm(points-a-t[..., None]*axis) <= .9986


def _measure(net, city, tree):
    p = np.asarray(net['nodes'], float)
    hubs = net['peaks']
    if not np.array_equal(p[hubs], city['peaks']) or not np.isfinite(p).all():
        return None
    graph = nx.Graph()
    hits = {}
    for i, j in net['links']:
        d = dist(p[i], p[j])
        if d <= 0 or graph.has_edge(i, j):
            return None
        graph.add_edge(i, j, weight=d)
        a, b = p[min(i, j)], p[max(i, j)]
        stops = a + (b-a)*np.linspace(0., 1., max(2, int(d/.05)+1))[:, None]
        hits[min(i, j), max(i, j)] = frozenset(k for row in tree.query_ball_point(stops, 1.)
                                               for k in row)
    if len(graph) != len(p) or not nx.is_connected(graph):
        return None
    rail = np.array([[s[i] for i in range(len(p))] for s in
                     (nx.single_source_dijkstra_path_length(graph, h, weight='weight') for h in hubs)])
    straight = cdist(p[hubs], p[hubs])
    inverse = 1./np.maximum(straight, 1.e-10)
    np.fill_diagonal(inverse, 0.)
    inverse /= len(hubs)*(len(hubs)-1)
    # A bridge is relevant only if peaks occur on both sides of it.
    exposed = set()
    for i, j in list(nx.bridges(graph)):
        edge = graph[i][j].copy()
        graph.remove_edge(i, j)
        k = len(set(hubs).intersection(nx.node_connected_component(graph, i)))
        if 0 < k < len(hubs):
            exposed.add((min(i, j), max(i, j)))
        graph.add_edge(i, j, **edge)
    km = graph.size(weight='weight')
    risk = sum(dist(p[i], p[j]) for i, j in sorted(exposed))/km
    return graph, hits, rail, inverse, exposed, km, risk


def _groups(g, p, hubs):
    """Partition into pendant edges, non-overlapping elbows, and straight links."""
    left = {tuple(sorted(edge)) for edge in g.edges}
    for j in sorted(g):
        if j not in hubs and g.degree(j) == 1:
            i = next(iter(g[j]))
            left.remove(tuple(sorted((i, j))))
            yield i, j, None, True
    bends = []
    for k in sorted(g):
        if k not in hubs and g.degree(k) == 2:
            i, j = sorted(g[k])
            if not g.has_edge(i, j):
                bends.append((dist(p[i], p[j])-dist(p[i], p[k])-dist(p[j], p[k]), i, j, k))
    for _, i, j, k in sorted(bends):
        edges = {tuple(sorted((i, k))), tuple(sorted((j, k)))}
        if edges <= left:
            left -= edges
            yield i, j, k, False
    for i, j in sorted(left):
        yield i, j, None, False


def _tangent_turns(a, v, normal, chord, along, side, r):
    """Intersect inward tangents from both ends of a route to nearby disks."""
    out = []
    for sign in (-1., 1.):
        ok = (along > 0.) & (along < chord) & (sign*side > r) & (sign*side < r+2.)
        u, y = along[ok], sign*side[ok]
        if not len(y):
            continue
        # A ray of slope s touches a walking disk when y-su = r sqrt(1+s²).
        # Intersecting that ray with the counterpart from the far end often
        # covers two or more homes at once without going to either centre.
        def slope(x):
            return (y*y-r*r)/(x*y+r*np.sqrt(x*x+y*y-r*r))
        left, right = slope(u)[:, None], slope(chord-u)[None, :]
        dx = chord*right/(left+right)
        dy = left*dx
        use = (dx >= u[:, None]-.01) & (dx <= u[None, :]+.01) & (dy < 2.)
        out.append(a + dx[use, None]*v + sign*dy[use, None]*normal)
    return out


def _alternatives(a, b, mid, leaf, old, length, tree):
    """Return the cheapest undominated geometries with distinct coverage."""
    chord = dist(a, b)
    if chord < 1.e-6:
        return []
    v = (b-a)/chord
    normal = np.array([-v[1], v[0]])
    radius = length + 1.7 if leaf else .5*(length+.45)+1.1
    local = np.array(sorted(tree.query_ball_point(a if leaf else (a+b)/2, radius)), int)
    x = tree.data[local]
    along = (x-a) @ v
    side = (x-a) @ normal
    # A disk's nearest point and the two intersections of neighbouring disks
    # are natural low-cost terminals. On through routes use a tangent bend.
    r = .9985
    if leaf:
        nearest = x - (x-a)*(r/np.maximum(_norm(x-a), r))[:, None]
        depth = np.sqrt(np.maximum(0., r*r-side*side))
        stop = a + (along-depth)[:, None]*v
        targets = [a[None], nearest, stop]
    else:
        tip = x - (r*np.sign(side))[:, None]*normal
        targets = [((a+b)/2)[None], tip]
        targets.extend(_tangent_turns(a, v, normal, chord, along, side, r))
        if mid is not None:
            foot = a + np.clip((mid-a)@v, 0., chord)*v
            targets.append(mid + np.linspace(.05, 1., 20)[:, None]*(foot-mid))
        # Off-centre turns trade tiny length changes for extra homes.
        t = np.arange(1, 10) / 10.
        offset = np.linspace(-1., 1., 41)*min(.24*chord, 1.7)
        targets.append((a+t[:, None, None]*(b-a)+offset[None, :, None]*normal).reshape(-1, 2))
    near = x if leaf else x[(along > -1.) & (along < chord+1.) & (abs(side) < 3.)]
    if len(near):
        pairs = sorted(cKDTree(near).query_pairs(2*r))
        if pairs:
            s, t = near[np.array(pairs)].transpose(1, 0, 2)
            w = t-s
            scale = np.sqrt(np.maximum(0., r*r/np.maximum((w*w).sum(1), 1.e-12)-.25))
            offset = np.column_stack((-w[:, 1], w[:, 0]))*scale[:, None]
            targets.extend([(s+t)/2+offset, (s+t)/2-offset])
    tips = np.vstack(targets)
    cost = _norm(tips-a)
    valid = (np.abs(tips) <= 30.).all(axis=1)
    if not leaf:
        valid &= (cost > 1.e-6) & (_norm(tips-b) > 1.e-6)
        cost += _norm(tips-b)
    valid &= cost <= length+(.6 if leaf else min(.42, .09*length))
    order = np.flatnonzero(valid)
    order = order[np.argsort(cost[order], kind='stable')]
    tips, cost = tips[order], cost[order]
    hit = _served(a, tips[:, None], x)
    if leaf:
        hit[cost < 1.e-6] = False
    else:
        hit |= _served(b, tips[:, None], x)
    # Packing turns a large set of similar bends into a few discrete choices.
    _, rows = np.unique(np.packbits(hit, axis=1), axis=0, return_index=True)
    keep = []
    for u in sorted(rows):
        served = frozenset(local[hit[u]].tolist())
        if cost[u] >= length-1.e-8 and served <= old:
            continue
        if any(served <= other for _, other, _ in keep):
            continue
        keep.append((float(cost[u]-length), served, tips[u].tolist() if cost[u] >= 1.e-6 else None))
    return keep


def _choose(choices, counts, mass, km, risk):
    """A multiple-choice covering problem with binary route changes.

    A cell gets at most one credit regardless of overlaps. Keeping the
    original is the zero vector. Only cells touched by a change need rows.
    """
    m = len(choices)
    affected = sorted(set().union(*(lost | gain for _, _, _, _, lost, gain, _ in choices)))
    index = {k: i for i, k in enumerate(affected)}
    n = len(affected)
    base = counts[affected]
    weights = mass[affected]
    if not n or weights.sum() == 0:
        return []
    weights = weights/weights.mean()
    rows, cols, values = [], [], []
    group_count = choices[-1][0]+1
    for j, (group, delta, detour, exposed, lost, gained, tip) in enumerate(choices):
        for cell in sorted(lost | gained):
            rows.append(index[cell])
            cols.append(j)
            values.append(1 if cell in lost else -1)
        rows.extend([n+group, n+group_count, n+group_count+1])
        cols.extend([j]*3)
        values.extend([1, detour*delta*1000., (exposed-risk-.003)*delta])
    for i in range(n):
        rows.extend([i, n+group_count+2])
        cols.extend([m+i, m+i])
        values.extend([1, -weights[i]])
    rhs = np.r_[base, np.ones(group_count), 3.9, .00299*km, -weights[base > 0].sum()]
    matrix = coo_matrix((values, (rows, cols)), shape=(len(rhs), m+n)).tocsc()
    objective = np.r_[[c[1] for c in choices], np.zeros(n)]
    result = milp(objective, integrality=np.r_[np.ones(m), np.zeros(n)], bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, -np.inf, rhs),
                  options={'node_limit': 120, 'mip_rel_gap': .004})
    if result.x is None:
        return []
    return [choices[i] for i in np.flatnonzero(result.x[:m] > .5)]


def improve(city, network):
    """Improve a connected design without changing the input dictionaries."""
    hubs = network['peaks']
    if len(hubs) < 2 or not city['people'] or not network['links']:
        return network
    people = np.asarray(city['people'], float)
    tree, mass = cKDTree(people[:, :2]), people[:, 2]
    p = np.asarray(network['nodes'], float)
    before = _measure(network, city, tree)
    if before is None:
        return network
    graph, hits, rail, inv, bridges, km, risk = before
    counts = np.zeros(len(mass), int)
    for covered in hits.values():
        counts[sorted(covered)] += 1
    groups = list(_groups(graph, p, set(hubs)))
    choices = []
    for g, (i, j, k, leaf) in enumerate(groups):
        edges = [(i, j)] if k is None else [(i, k), (k, j)]
        edges = [tuple(sorted(e)) for e in edges]
        old = frozenset().union(*(hits[e] for e in edges))
        length = sum(dist(p[a], p[b]) for a, b in edges)
        # Under a change in length, the old routes bound new shortest paths.
        through = rail[:, i, None]+length+rail[None, :, j]
        traffic = float(inv[np.minimum(through, through.T) <= rail[:, hubs]+1.e-9].sum())
        exposed = int(edges[0] in bridges)
        for delta, served, tip in _alternatives(p[i], p[j], None if k is None else p[k],
                                                 leaf, old, length, tree):
            choices.append((g, delta, traffic, exposed, old-served, served-old, tip))
        # Overlapping legs in an elbow are one service source in this model.
        if k is not None:
            counts[sorted(hits[edges[0]] & hits[edges[1]])] -= 1
    if not choices:
        return network
    selected = _choose(choices, counts, mass, km, risk)
    if not selected:
        return network
    replace = {g: tip for g, *_, tip in selected}
    nodes, links = p.tolist(), []
    for g, (i, j, k, leaf) in enumerate(groups):
        if g not in replace:
            links.extend([(i, j)] if k is None else [(i, k), (k, j)])
        elif replace[g] is not None:
            t = len(nodes)
            nodes.append(replace[g])
            links.append((i, t))
            if not leaf:
                links.append((t, j))
    ids = sorted({v for e in links for v in e})
    remap = {x: y for y, x in enumerate(ids)}
    candidate = dict(nodes=[nodes[i] for i in ids], links=[[remap[i], remap[j]] for i, j in links],
                     peaks=[remap[i] for i in hubs])
    after = _measure(candidate, city, tree)
    if after is None:
        return network
    _, fresh, paths, _, _, cost, exposure = after
    reached = sorted(frozenset().union(*fresh.values()))
    if (cost >= km-1.e-6 or exposure > risk+.003 or
            ((paths[:, candidate['peaks']]-rail[:, hubs])*inv).sum() > .004 or
            mass[reached].sum() < mass[counts > 0].sum()):
        return network
    return candidate
