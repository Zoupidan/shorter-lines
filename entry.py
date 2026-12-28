"""Railway design from a cloud of residents and population peaks, in kilometres."""
import json
import os
import sys

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from backbone import build


# Leave room for the scorer sampling the track at discrete intervals.
RADIUS = 0.9985


def dot(a, b):
    return (a * b).sum(axis=-1)


def norm(v):
    return np.sqrt(dot(v, v))


def foot(points, a, b):
    u = b - a
    t = dot(points - a, u) / np.maximum(dot(u, u), 1e-16)
    return a + np.clip(t, 0.0, 1.0)[..., None] * u


def serve(points, a, b):
    gap = points - foot(points, a, b)
    return dot(gap, gap) <= RADIUS**2


def alternatives(a, b, homes):
    """Try a bend towards each catchment, plus a small family of parallel offsets."""
    length = norm(b-a)
    axis = (b-a)/length
    across = np.array([-axis[1], axis[0]])
    along = dot(homes-a, axis)
    side = dot(homes-a, across)
    rows = np.flatnonzero((along > 0) & (along < length) & (np.abs(side) <= 1.1 + length*.2))
    points = homes[rows]
    turns = np.array([.18, .30, .42, .50, .58, .70, .82])
    shift = np.linspace(-1.0, 1.0, 41) * min(length*.18, 1.9)
    bends = a + (turns[:, None, None] * length * axis + shift[None, :, None] * across).reshape(-1, 2)
    y = side[rows]
    hinge = points - np.sign(y)[:, None] * across * (RADIUS-1e-5)
    bends = np.vstack(((a+b)/2, hinge[np.abs(y) > RADIUS], bends))
    excess = norm(bends-a) + norm(bends-b) - length
    valid = (excess <= .065 * length) & (np.abs(bends) <= 30).all(1)
    valid[0] = True
    bends, excess = bends[valid], excess[valid]
    excess[0] = 0
    hit = serve(points, a, bends[:, None]) | serve(points, bends[:, None], b)
    # End caps are constant and do not influence the choice of route.
    return rows, bends, excess, hit


def shape(peaks, edges, homes, mass):
    """A resident gets one vote, even if reached by several alternative lines."""
    options = [alternatives(peaks[i], peaks[j], homes) for i, j in edges]
    covered = np.zeros(len(homes), dtype=int)
    chosen = np.zeros(len(edges), dtype=int)
    for rows, _, _, hit in options:
        covered[rows] += hit[0]
    price = 1.6 * (mass @ mass)
    for order in (range(len(edges)), reversed(range(len(edges))), range(len(edges))):
        for k in order:
            rows, bends, extra, hit = options[k]
            covered[rows] -= hit[chosen[k]]
            gain = hit @ (mass[rows] * (covered[rows] == 0))
            chosen[k] = np.argmax(gain - price * extra)
            covered[rows] += hit[chosen[k]]
    nodes = list(peaks)
    links = []
    for k, (i, j) in enumerate(edges):
        if options[k][2][chosen[k]] > 1e-8:
            v = len(nodes)
            nodes.append(options[k][1][chosen[k]])
            links.extend([(i, v), (v, j)])
        else:
            links.append((i, j))
    return nodes, links


def catchments(homes, mass):
    """Two neighbouring cells can often share a feeder terminus at their disk intersection."""
    ranked = np.argsort(-mass, kind='stable')
    limit = 1 + int(np.searchsorted(np.cumsum(mass[ranked]), .95))
    centres = homes[ranked[:min(2500, limit)]]
    pairs = sorted(cKDTree(centres).query_pairs(2*(RADIUS-1e-5)))
    if not pairs:
        return centres
    left, right = centres[np.array(pairs)].transpose(1, 0, 2)
    delta = left - right
    midpoint = (left + right)/2
    factor = np.sqrt(np.maximum(0., (RADIUS-1e-5)**2 / np.maximum(dot(delta, delta), 1e-12) - .25))
    offset = np.column_stack((-delta[:, 1], delta[:, 0])) * factor[:, None]
    ends = np.vstack((midpoint + offset, midpoint - offset))
    return np.vstack((centres, ends[(np.abs(ends) <= 30).all(1)]))


def feeders(nodes, links, homes, mass, goal):
    """Grow from the nearest point on any existing track, one connected spur at a time."""
    near = np.zeros(len(homes), bool)
    for i, j in links:
        near |= serve(homes, nodes[i], nodes[j])
    if mass[near].sum() >= goal:
        return
    ends = catchments(homes, mass)
    # Maintain a candidate's nearest track and all residents served by the segment to it.
    # On each round only terminals closer to the latest addition need a new projection.
    distance = np.full(len(ends), np.inf)
    anchor = np.zeros_like(ends)
    owner = np.zeros(len(ends), int)

    def offer(k):
        i, j = links[k]
        q = foot(ends, nodes[i], nodes[j])
        d = norm(q-ends)
        update = d < distance - 1e-9
        anchor[update], owner[update], distance[update] = q[update], k, d[update]
        return np.flatnonzero(update)

    for k in range(len(links)):
        offer(k)
    grid = cKDTree(homes)
    choices = np.arange(len(ends))
    resident = np.empty(0, int)
    route = np.empty(0, int)
    for _ in range(650):
        if mass[near].sum() >= goal:
            break
        # Endpoints are either cell centres or shared stops on two disk boundaries.
        valid = (distance[choices] > .025) & (distance[choices] < 7.5)
        new = choices[valid]
        if len(new):
            sets = grid.query_ball_point((anchor[new]+ends[new])/2, distance[new]*.5 + 1.001)
            which = np.repeat(new, np.fromiter(map(len, sets), int))
            ids = np.concatenate(sets).astype(int)
            keep = (~near[ids]) & serve(homes[ids], anchor[which], ends[which])
            route = np.concatenate((route, which[keep]))
            resident = np.concatenate((resident, ids[keep]))
        if not len(route):
            break
        served = np.bincount(route, weights=mass[resident], minlength=len(ends))
        value = served / (distance + .085)
        t = int(np.argmax(value))
        if value[t] <= 0:
            break
        k = owner[t]
        i, j = links[k]
        start, stop = anchor[t].copy(), ends[t].copy()
        # Stop at the first point along the ray that serves the whole winning set.
        vec = (stop-start)/distance[t]
        dif = homes[resident[route == t]]-start
        along = dot(dif, vec)
        depth = np.sqrt(np.maximum(0., RADIUS**2 - dot(dif, dif) + along**2))
        stop = start + vec * min(distance[t], max(.025, float((along-depth).max()) + 1e-6))
        if norm(start-nodes[i]) < 1e-8:
            root = i
        elif norm(start-nodes[j]) < 1e-8:
            root = j
        else:
            root = len(nodes)
            nodes.append(start)
            links[k] = (i, root)
            links.append((root, j))
            # Splitting a segment changes its index but not its geometry.
            move = (owner == k) & (dot(anchor-start, nodes[j]-start) > 0)
            owner[move] = len(links)-1
        links.append((root, len(nodes)))
        nodes.append(stop)
        near |= serve(homes, start, stop)
        choices = offer(len(links)-1)
        changed = np.zeros(len(ends), bool)
        changed[choices] = True
        keep = ~changed[route] & ~near[resident]
        route, resident = route[keep], resident[keep]


def directness(xy, links, n):
    a, b = links.T
    lines = csr_matrix((norm(xy[a]-xy[b]), (a, b)), shape=(len(xy), len(xy)))
    network = dijkstra(lines, indices=np.arange(n), directed=False)[:, :n]
    direct = cdist(xy[:n], xy[:n])
    return float((network / (direct + np.eye(n))).sum() / (n*(n-1)))


def tighten(nodes, links, homes, n):
    """Slide junctions to shorten the network while keeping every served cell."""
    xy = np.array(nodes)
    lines = np.array(links)
    adj = [[] for _ in nodes]
    hits = np.empty((len(links), len(homes)), bool)
    for k, (i, j) in enumerate(links):
        adj[i].append((k, j))
        adj[j].append((k, i))
        hits[k] = serve(homes, xy[i], xy[j])
    count = hits.sum(axis=0)
    limit = directness(xy, lines, n) + .012
    for _ in range(4):
        previous = xy.copy()
        for i in range(len(nodes)-1, n-1, -1):
            idx, other = np.array(adj[i]).T
            p, q = xy[i], xy[other]
            lengths = norm(q-p)
            # Move along a geometric median iteration, towards the chord or
            # along a tributary. This also lets a spur shrink into its parent.
            dest = [np.average(q, axis=0, weights=1/np.maximum(lengths, .015))]
            if len(q) == 2:
                dest.append(foot(p, q[0], q[1]))
            else:
                dest.extend(q)
            cuts = np.array([.025, .06, .12, .20, .34, .5, .68, .83, .96, 1.])
            probes = p + ((np.array(dest)-p)[:, None]*cuts[None, :, None]).reshape(-1, 2)
            costs = norm(probes[:, None]-q).sum(axis=1)
            probes = probes[np.argsort(costs, kind='stable')[:np.count_nonzero(costs < lengths.sum()-1e-6)]]
            if not len(probes):
                continue
            loss = hits[idx].sum(axis=0)
            critical = homes[(loss > 0) & (count == loss)]
            reaches = serve(critical, probes[:, None, None], q[:, None]).any(axis=1)
            good = np.flatnonzero(reaches.all(axis=1))
            if len(good):
                xy[i] = probes[good[0]]
                hits[idx] = serve(homes, xy[i], q[:, None])
                count += hits[idx].sum(axis=0)-loss
        if directness(xy, lines, n) > limit:
            xy = previous
            break
    # Collapse coinciding endpoints of fully retracted feeders.
    index, out, kept = {}, [], set()
    for p in xy:
        key = tuple(p.round(9))
        if key not in index:
            index[key] = len(out)
            out.append(p.tolist())
    ids = [index[tuple(p.round(9))] for p in xy]
    for i, j in links:
        if ids[i] != ids[j]:
            kept.add(tuple(sorted((ids[i], ids[j]))))
    return out, [list(link) for link in sorted(kept)]


def solve(city):
    peaks = np.asarray(city['peaks'], float)
    people = np.asarray(city['people'], float)
    homes = people[:, :2]
    total = people[:, 2].sum()
    mass = people[:, 2]/total
    edges = build(peaks, people)
    nodes, links = shape(peaks, edges, homes, mass)
    # A dense inner district can support a higher coverage target at low cost.
    central = mass[norm(homes) < 10].sum()
    urban_scale = np.clip(np.log2(total/3_000_000), 0., 1.)
    goal = min(.80, .64 + .11*urban_scale + .24*max(0., central-.40))
    feeders(nodes, links, homes, mass, goal)
    nodes, links = tighten(nodes, links, homes, len(peaks))
    return {'nodes': nodes, 'links': links, 'peaks': list(range(len(peaks)))}


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as source:
        network = solve(json.load(source))
    with open(sys.argv[2], 'w', encoding='utf-8') as output:
        json.dump(network, output, allow_nan=False)
