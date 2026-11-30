# Asteroid orbit determination with Gaia FPR astrometry

This repository contains code that was used to generate results for the thesis titled
"Asteroid orbit determination with Gaia FPR astrometry". Main contents:

- analysis: contains scripts that were used to generate the results for the thesis
- data: contains code used to process the data. Note that the following (large) datasets are not part of the repository,
and need to be downloaded separately to run most code:
  - DAMIT shape models
  - JPL DE441 ephemerides
  - SiMDA asteroid masses and uncertainty
  - Gaia astrometry and asteroid orbital data
  - JPL SBDB diameters and orbit elements
- postprocessing: contains some helper functions used to generate results
- simulations: main tools used to run batches of estimations
- tests: unit tests
- validation: miscellaneous code related to validation

The code is based on an outdated Tudat version (PR 721). Also requires ``seaborn`` and ``trimesh`` as optional dependencies.

Contact: y.verhulst01@icloud.com