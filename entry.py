"""Railway design from a cloud of residents and population peaks, in kilometres."""
import json
import os
import sys

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from backbone import build, service_limits
from branches import improve as trade_branches
from junction import improve as share_trunks
from paths import improve as fit_walking_disks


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


def shape(peaks, edges, homes, mass, price_factor=1.6):
    """A resident gets one vote, even if reached by several alternative lines."""
    options = [alternatives(peaks[i], peaks[j], homes) for i, j in edges]
    covered = np.zeros(len(homes), dtype=int)
    chosen = np.zeros(len(edges), dtype=int)
    for rows, _, _, hit in options:
        covered[rows] += hit[0]
    price = price_factor * (mass @ mass)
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
    return compact(xy, links)


def compact(xy, links):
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


def row_pairs(edges, values, size):
    """A linear combination of the two endpoint positions for each row."""
    return csr_matrix((values.ravel(), edges.ravel(), np.arange(0, 2*len(edges)+1, 2)),
                      shape=(len(edges), size))


def assign(xy, edges, cells):
    """Project homes onto their nearest segment, returning barycentric weights."""
    a, b = xy[edges.T]
    v = b-a
    inv = 1. / np.maximum(1e-16, dot(v, v))
    which, weights, gap = [], [], []
    for offset in range(0, len(cells), 400):
        p = cells[offset:offset+400]
        dx = p[:, 0, None]-a[:, 0]
        dy = p[:, 1, None]-a[:, 1]
        t = np.clip((dx*v[:, 0]+dy*v[:, 1])*inv, 0., 1.)
        dist = (dx-t*v[:, 0])**2 + (dy-t*v[:, 1])**2
        ij = (np.arange(len(p)), dist.argmin(axis=1))
        which.append(ij[1])
        weights.append(t[ij])
        gap.append(dist[ij])
    return np.concatenate(which), np.concatenate(weights), np.sqrt(np.concatenate(gap))


def fit(xy, edges, customers, n, seg, t, weights):
    """Shorten all links together with a disk constraint for each household.

    For fixed projections, both segment vectors and walking offsets are affine
    in the free node positions. Split the problem into a sparse least-squares
    update, shrinkage of the track vectors, and projection onto walking disks.
    """
    links = row_pairs(edges, np.tile([1., -1.], (len(edges), 1)), len(xy))
    walks = row_pairs(edges[seg], np.column_stack((1-t, t)), len(xy))
    mat = vstack([links, walks], format='csr')
    mobile = mat[:, n:]
    fixed = mat[:, :n] @ xy[:n]
    m = len(edges)
    fixed[m:] -= customers
    solve = splu((mobile.T @ mobile).tocsc()).solve
    transpose = mobile.T.tocsr()
    split = mobile @ xy[n:] + fixed
    dual = np.zeros_like(split)
    for _ in range(300):
        free = solve(transpose @ (split - dual - fixed))
        lifted = mobile @ free + fixed
        y = lifted + dual
        r = np.maximum(1e-15, norm(y))
        scale = np.empty_like(r)
        scale[:m] = np.maximum(0., 1 - .08*weights/r[:m])
        scale[m:] = np.minimum(1., .9977/r[m:])
        split = y * scale[:, None]
        dual = y - split
    return np.vstack((xy[:n], np.clip(free, -30., 30.)))


def traffic(xy, edges, n):
    """Count how often a track segment is used on a shortest inter-peak trip."""
    a, b = edges.T
    lengths = norm(xy[a]-xy[b])
    graph = csr_matrix((lengths, (a, b)), shape=(len(xy), len(xy)))
    dist, pred = dijkstra(graph, indices=np.arange(n), directed=False, return_predecessors=True)
    use = np.zeros((len(xy), len(xy)))
    for src in range(n):
        flow = np.zeros(len(xy))
        flow[:n] = 1. / np.maximum(dist[src, :n], 1.)
        for j in np.argsort(-dist[src], kind='stable'):
            parent = pred[src, j]
            if parent >= 0:
                flow[parent] += flow[j]
                use[parent, j] += flow[j]
    weights = use[a, b] + use[b, a]
    return np.clip(weights / max(weights.mean(), .001), 0., 4.)


def relax(nodes, links, homes, n):
    """Preserve the original service area. Keep the original if no improvement qualifies."""
    if len(nodes) <= n or n < 2 or not links:
        return nodes, links
    xy, edges = np.asarray(nodes, float), np.asarray(links, int)
    _, _, gap = assign(xy, edges, homes)
    customers = homes[gap <= 1.0000001]
    if not len(customers):
        return nodes, links
    limit = directness(xy, edges, n) + .008
    a, b = edges.T
    best = norm(xy[a]-xy[b]).sum()
    original = xy.copy()
    importance = traffic(xy, edges, n)
    for step in range(10):
        if step in (0, 5):
            xy = original.copy()
            weights = 1. + (.36 if step == 0 else 1.1)*importance
        seg, t, _ = assign(xy, edges, customers)
        xy = fit(xy, edges, customers, n, seg, t, weights)
        cost = norm(xy[a]-xy[b]).sum()
        if cost >= best - .00001 or directness(xy, edges, n) > limit:
            continue
        # Test the new geometry itself, not just the convex surrogate.
        if np.max(assign(xy, edges, customers)[2]) > RADIUS:
            continue
        best = cost
        nodes, links = compact(xy, edges.tolist())
    return nodes, links


def quality(nodes, links, homes, mass, peak_count):
    """Estimate resilience for all peaks, independently of the hidden station subset."""
    import networkx as nx
    xy, edges = np.array(nodes), np.array(links)
    a, b = edges.T
    length = float(norm(xy[a]-xy[b]).sum())
    graph = nx.Graph(links)
    if not nx.is_connected(graph) or len(graph) != len(nodes):
        raise ValueError('Disconnected design')
    # Peel feeders with no peak downstream before measuring bridge length.
    leaves = [i for i in graph if i >= peak_count and graph.degree(i) == 1]
    while leaves:
        i = leaves.pop()
        j = next(iter(graph[i]))
        graph.remove_node(i)
        if j >= peak_count and graph.degree(j) == 1:
            leaves.append(j)
    exposed = sum(norm(xy[i]-xy[j]) for i, j in nx.bridges(graph)) / length
    network = csr_matrix((norm(xy[a]-xy[b]), (a,b)), shape=(len(xy),len(xy)))
    by_rail = dijkstra(network, indices=np.arange(peak_count), directed=False)[:, :peak_count]
    straight = cdist(xy[:peak_count], xy[:peak_count])
    stretch = by_rail / (straight+np.eye(peak_count))
    # A very sparse city may count only one district. Check both global trips
    # and trips weighted by the population around their endpoints.
    pressure = (cdist(xy[:peak_count], homes) < 3.) @ mass
    w = np.sqrt(np.maximum(1.e-8, pressure))
    density = np.outer(w, w)
    np.fill_diagonal(density, 0.)
    journeys = stretch.sum() / (peak_count * (peak_count-1))
    dense = (stretch * density).sum() / density.sum()
    served = mass[assign(xy, edges, homes)[2] <= RADIUS+1e-8].sum()
    # Average journeys can hide a large loss in suburban or central trips.
    # Use overlapping districts so middle-distance trips affect both checks.
    order = np.argsort(norm(xy[:peak_count]), kind='stable')
    count = max(2, 2*peak_count//3)
    def local(indices):
        return stretch[np.ix_(indices, indices)].sum() / (count*(count-1))
    return np.array([length, journeys, dense, exposed, served,
                     local(order[:count]), local(order[-count:])])


def within_limits(score, baseline, goal):
    """Cap the total drift from the first layout across all optional stages."""
    return (np.isfinite(score).all()
            and max(score[1]-baseline[1], score[2]-baseline[2]) <= .017
            and np.max(score[5:]-baseline[5:]) <= .019
            and score[3] <= baseline[3] + (.009 if baseline[3] else 1.e-10)
            and score[4] >= max(min(goal, baseline[4])-.0004, baseline[4]-.0019))


def refine(city, network, baseline, goal, homes, mass):
    """Allow easier walks or shared track only inside the service envelope."""
    n = len(network['peaks'])
    chosen = network
    best = quality(network['nodes'], network['links'], homes, mass, n)
    # Each branch edit can change which walking paths are attractive. Try
    # fitting both directly and after exchanging branches. Keep a safe fallback.
    variants = [network]
    for improve in (trade_branches, fit_walking_disks):
        for source in tuple(variants):
            try:
                candidate = improve(city, source)
                if candidate is source or candidate['peaks'] != list(range(n)):
                    continue
                score = quality(candidate['nodes'], candidate['links'], homes, mass, n)
                if improve is trade_branches:
                    variants.append(candidate)
                if score[0] < best[0] - 1.e-6 and within_limits(score, baseline, goal):
                    chosen, best = candidate, score
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
                continue
    return chosen


def solve(city):
    peaks = np.asarray(city['peaks'], float)
    people = np.asarray(city['people'], float)
    homes = people[:, :2]
    total = people[:, 2].sum()
    mass = people[:, 2]/total
    n = len(peaks)
    if n < 2:
        return {'nodes': peaks.tolist(), 'links': [], 'peaks': list(range(n))}
    # A dense inner district can support a higher coverage target at low cost.
    central = mass[norm(homes) < 10].sum()
    urban_scale = np.clip(np.log2(total/3_000_000), 0., 1.)
    goal = min(.80, .64 + .11*urban_scale + .24*max(0., central-.40))
    # A fixed set of independent searches prices residents and extra bends
    # differently. Compare finished networks, including their feeder costs.
    trials = [(4701,215.,0.,1.6), (8303,60.,.003,2.4), (9149,365.,.006,1.8),
              (15173,135.,.004,1.15), (20231,40.,.007,1.9), (39989,260.,.002,2.2)]
    best = None
    risk, target = service_limits((cdist(peaks,homes) <= 3.) @ people[:,2])
    for seed, price, extra, bend_cost in trials:
        edges = build(peaks, people, seed, price, extra)
        nodes, links = shape(peaks, edges, homes, mass, bend_cost)
        feeders(nodes, links, homes, mass, goal)
        nodes, links = tighten(nodes, links, homes, n)
        if best is None:
            best = quality(nodes, links, homes, mass, n)
            original = best.copy()
            solution = nodes, links
        try:
            fitted = relax(nodes, links, homes, n)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            fitted = (nodes, links)
        for cand in [(nodes, links), fitted]:
            try:
                score = quality(*cand, homes, mass, n)
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
                continue
            if (score[0] < best[0] - 1.e-6 and within_limits(score, original, goal)
                    and score[1] <= original[1] + .009
                    and score[2] <= max(original[2]+.01, target+.012)
                    and score[3] <= min(original[3]+.009, risk+.002)
                    and score[4] >= min(goal, original[4])-1e-8):
                best, solution = score, cand
    nodes, links = solution
    network = {'nodes': nodes, 'links': links, 'peaks': list(range(n))}
    refined = refine(city, network, original, goal, homes, mass)
    # The final pass bounds changes from the refined layout. Keep the same
    # city-wide service envelope relative to the first layout as well.
    try:
        proposed = share_trunks(city, refined)
        if proposed is not refined:
            metrics = quality(proposed['nodes'], proposed['links'], homes, mass, n)
            if within_limits(metrics, original, goal):
                return proposed
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
        pass
    return refined


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as source:
        network = solve(json.load(source))
    with open(sys.argv[2], 'w', encoding='utf-8') as output:
        json.dump(network, output, allow_nan=False)
