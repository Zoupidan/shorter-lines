# Shorter Lines

**Practice score** · 55.3 across five cities, all five passed.<br>
**Method** · I start with a ring through the population peaks, trade links to shorten trips and add branches until enough residents can walk to a line. I then let two routes share their first stretch where a new junction saves track, preserves service and limits extra travel for smaller groups of stations.<br>
**Biggest saving** · The largest early cut came in Vienna, from 409.4 to 334.7 km, when I allowed a small share of vulnerable track based on local density and adjusted routes to serve more homes.<br>
**Failure risk** · A city whose real stations serve just a few outlying peaks can have much worse detours on those trips than our citywide averages suggest.

## Running the entry

Keep all five Python files together. Use Python 3.12 and the versions of NumPy, SciPy, NetworkX and Pillow in the [challenge kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Run `python entry.py city.json network.json` with the two input fields `people` and `peaks`. To reproduce the practice result from the kit directory, use `python score.py --run /path/to/entry.py`.

## Why share a trunk?

Two lines leaving a station in nearly the same direction may run side by side for a kilometre. A single track can take both routes part of the way. The challenge is where to put the fork. Too close to the station and it saves little. Too far away and a short trip on one arm can turn into a long detour. The program tries several fork locations, including ones beyond ordinary bends. It rejects a new shared stretch if cutting it would separate the two arms from the station.

The final pass measures the change in each trip's ratio of rail distance to straight-line distance. For a group of at least k stations, each station's average increase is bounded by its worst k−1 increases. The average of the k largest such bounds then bounds the entire group. With 50 peaks the program sets k to 16 and allows at most 0.0098 extra mean detour in any group that large. Smaller groups can see larger increases. These limits compare the final pass with its input network.

## Five practice cities

| City | Track (km) | People within 1 km | Mean detour | Vulnerable track | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 336.2 | 70.28% | 1.3607 | 1.22% | 36.5 |
| Madrid | 380.6 | 76.53% | 1.3691 | 1.33% | 53.6 |
| Seoul | 507.8 | 75.10% | 1.3665 | 0.00% | 46.1 |
| Vienna | 330.5 | 69.73% | 1.3804 | 11.90% | 54.3 |
| Warsaw | 363.1 | 66.56% | 1.3166 | 12.06% | 86.2 |

The preceding version scored 55.4. The shared stretches save about 3 km across these cities with unchanged measured coverage. In Vienna, the share of vulnerable track rose from 11.88% to 11.90% as total track shortened. Only the organiser's run in five unseen cities determines the final score.

The practice kit uses WorldPop 2020 population data and railway data from OpenStreetMap contributors. The model omits terrain, construction costs and operating constraints.
