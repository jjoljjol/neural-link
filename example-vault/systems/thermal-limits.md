---
title: Thermal Limits
tags: [systems, gpu, safety]
---
# Thermal Limits

Long GPU runs can heat a laptop. The optional thermal guard pauses work when
the hottest temperature sensor reaches 88 C and aborts with an error at 90 C.
Both thresholds can be changed.

## Default behaviour
The guard is off by default. Enable it with `--thermal-guard` or the
environment variable `NEURAL_LINK_THERMAL_GUARD=1`. When disabled, no sensor
is read and normal work is not blocked.

The guard runs between embedding batches and before scoring or ranking. It
reads Linux hwmon temperature inputs. On systems without hwmon it returns
without blocking.

See [[GPU Computing]].
