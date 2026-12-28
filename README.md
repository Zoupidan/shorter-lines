# Shorter Lines

**Practice score** · 56.4, all five cities passed. Lower is better.<br>
**Method** · I start with a ring through the population peaks and exchange links to shorten trips while limiting how much track can isolate a peak. I bend lines towards unserved homes, add short branches where the most residents benefit per kilometre, and slide junctions to trim track without losing coverage.<br>
**Biggest saving** · Letting quieter districts use branches freed up the most track in Vienna, where the revised network used 334.7 km against 409.4 km in the first version.<br>
**Failure risk** · A city with sparse outer districts and a well-connected suburban railway could have fewer vulnerable links than the model anticipates.

## Run

Use Python 3.12 and the versions of NumPy and SciPy listed in the [challenge kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Keep both Python files in one directory. To generate one network from a stripped input, run `python entry.py city.json network.json`. To reproduce the practice score, run `python score.py --run /path/to/entry.py` from the kit directory with all four kit dependencies installed.

The search uses seed 4701 and a fixed step count. It tests directness across all pairs and again with extra weight on densely populated areas. The population within 3 km of a typical peak sets the budget for vulnerable links. The coverage target uses the total population and the share of residents within 10 km of the origin. These are estimates. The solver sees only `people` and `peaks`.

## Practice results

| City | Track (km) | People within 1 km | Mean detour | Vulnerable track | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 343.1 | 70.43% | 1.3535 | 1.23% | 37.2 |
| Madrid | 387.5 | 76.52% | 1.3714 | 1.10% | 54.5 |
| Seoul | 525.6 | 75.04% | 1.3531 | 0.00% | 47.7 |
| Vienna | 334.7 | 69.66% | 1.3905 | 11.60% | 55.0 |
| Warsaw | 369.8 | 66.55% | 1.3421 | 12.34% | 87.8 |

Practice data courtesy of the challenge kit, with population from WorldPop 2020 and reference railways from OpenStreetMap contributors. The final uses five unseen cities.
