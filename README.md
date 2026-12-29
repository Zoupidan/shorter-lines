# Shorter Lines

**Practice score** · 55.4 across five cities, all five passed.<br>
**Method** · I start with a ring of population peaks, then trade links to shorten trips while limiting the track whose loss could strand a district. I compare six designs, exchange branches to serve more people per kilometre and shift bends within walking distance of homes while checking trips in both central and outer districts.<br>
**Biggest saving** · Moving from a fully redundant core to a density-based allowance for branches made the largest early difference in Vienna, where the design went from 409.4 to 334.7 km.<br>
**Failure risk** · A final city could count an unusual group of outlying stations whose journeys are less direct than the district averages suggest.

## Running the entry

Keep all four Python files together. Use Python 3.12 and the versions of NumPy, SciPy, NetworkX and Pillow in the [challenge kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Run `python entry.py city.json network.json` with the two input fields `people` and `peaks`. To reproduce the practice run from the kit directory, use `python score.py --run /path/to/entry.py`.

## What changed

The earlier public version scored 56.4. This revision saves 39.5 km across the practice set. Its largest reduction is 17.1 km in Seoul. These are sums and differences of the scorer's rounded city lengths.

The core search uses six fixed seeds and step counts. A mixed-integer model weighs alternative terminals and bends. A second pass lets nearby lines share a stem and moves the places where a line meets each resident's walking radius. The first design remains available if the alternatives would make service too fragile or trips too long. Aggregate coverage can stay steady while the set of people near a line changes.

| City | Track (km) | People within 1 km | Mean detour | Vulnerable track | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 337.0 | 70.28% | 1.3622 | 1.22% | 36.5 |
| Madrid | 381.3 | 76.53% | 1.3689 | 1.33% | 53.7 |
| Seoul | 508.5 | 75.10% | 1.3664 | 0.00% | 46.2 |
| Vienna | 331.0 | 69.73% | 1.3805 | 11.88% | 54.4 |
| Warsaw | 363.4 | 66.56% | 1.3148 | 12.05% | 86.3 |

Practice data come from the challenge kit, with WorldPop 2020 population data and reference railways from OpenStreetMap contributors. The five final cities are unknown. These networks model a competition task and omit terrain, costs and engineering constraints.
