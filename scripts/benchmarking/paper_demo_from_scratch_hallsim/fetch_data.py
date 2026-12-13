"""Download GSE248823 with hallsim's GEO fetcher.

python fetch_data.py OUT_DIR
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

from hallsim.gene_reporters import fetch_geo_series  # noqa: E402

ACCESSION = "GSE248823"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
fetch_geo_series(
    ACCESSION,
    out / f"{ACCESSION}_series_matrix.txt",
    out / f"{ACCESSION}_platform.txt",
)
