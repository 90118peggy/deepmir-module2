# Data and external assets

## Included

Source code, settings, source manifests, diagnostic reports and hashes.
The preserved reports describe a historical 38-track FMA exploration,
a ten-track training pilot and nineteen older calibration tracks.

## Excluded

Audio, complete third-party lyrics, embeddings, caches, checkpoints, adapters,
credentials and private transfer receipts. Git ignores these paths and formats.
A fresh clone can inspect the experiment but cannot synthesize audio by itself.

## Unresolved data gates

Nine of the ten pilot training tracks have conflicting FMA vs. embedded license
metadata. Recording/master provenance is incomplete for some candidates.
The saved [rights audit](../reports/pilot/rights_audit.json) records these issues;
the corpus is **not cleared for formal expansion or redistribution**.

Music4All was not obtained for this pilot. The three engineering fixtures from
HW3 were not used as this experiment's ten-track training set.

B is the existing Jonathan Coulton *Code Monkey* (2006) classroom excerpt.
It is not included here. Preserve attribution and the agreed noncommercial
classroom scope; do not substitute a different recording and claim the same
PCM verification.

Sources:
[FMA project](https://github.com/mdeff/fma),
[Code Monkey original post](https://www.jonathancoulton.com/2006/04/14/thing-a-week-29-code-monkey/),
[Jonathan Coulton FAQ](https://www.jonathancoulton.com/faq/).

The data acquisition scripts are preserved for inspection. They are not run by
the default checks. Reassess source access, rights and recording dates before
using them for another experiment.
