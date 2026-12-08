#!/bin/bash
# Recomputes the cached forecasts of data/forecast/ used by Fig. 3 and
# Table I of the Letter. Run from the repo root, one step at a time: each
# call of forecast_mixture.py takes about 8 min and 5 GB of memory.
# PYTHON selects the interpreter (an environment with gwfast).
set -e
P=${PYTHON:-python}
S=scripts
# A# network: antenna patterns and rates (the other networks are cached,
# see generate_antenna_patterns.py and generate_rates_pop.py)
$P -u -W ignore $S/network_asharp.py
# LSD (mixture likelihood, images above a = 3), fiducial merger rate
A_MIN=3 RATE_Z=MD NETS=LVK_O5,ET,CE $P -u -W ignore $S/forecast_mixture.py
A_MIN=3 RATE_Z=MD NETS=LVK_Asharp $P -u -W ignore $S/forecast_mixture.py
# constant comoving rate (Table I)
A_MIN=3 NETS=ET,CE $P -u -W ignore $S/forecast_mixture.py
A_MIN=3 NETS=LVK_O5 $P -u -W ignore $S/forecast_mixture.py
# standard analysis of image pairs, both rates
$P -u -W ignore $S/forecast_pairs.py
NETS=LVK_Asharp $P -u -W ignore $S/forecast_pairs.py
echo ALL DONE
