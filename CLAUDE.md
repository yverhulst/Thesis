
INSTRUCTIONS:
Be concise in your textual responses where possible. Explain concepts clearly and avoid using heavy jargon. Aim for simplicity in the code, don't overcomplicate it and don't add too many helper functions.

CODEBASE STRUCTURE:
Tudatpy is used for orbit propagation/estimation, and code that uses tudatpy must be run in the tudatpy-dev conda environment. Wrappers around this functionality are in simulations/ and are the core of the codebase. Data is retrieved from the Gaia archive, see data/gaia_astrometry.py. Code related to specific analyses for the thesis are in analyses/. Ignore anything in Sandbox/ and old/.


