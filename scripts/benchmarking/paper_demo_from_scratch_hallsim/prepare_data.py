"""The 24 measured fold changes from GSE248823, read with hallsim's GEO
reader, beside the Vivarium build's data_deltas.json.

    python prepare_data.py GEO_DIR DATA_DELTAS.json OUT.json
"""

import json
import logging
import re
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

from hallsim.gene_reporters import GeneExpressionDataset  # noqa: E402

sys.path.append(
    str(
        Path(__file__).resolve().parents[1]
        / "paper_demo_from_scratch_vivarium"
    )
)
import spec  # noqa: E402

log = logging.getLogger("prepare_data")
ACCESSION = "GSE248823"
GENES = list(spec.REPORTERS)
ARM_GROUP = {"DDIS": "ETOPOSIDE", "RAPA": "ETOPOSIDE_RAPAMYCIN"}
BASELINE = "ETOPOSIDE_D00"


def sample_groups(series_matrix_path):
    """``{ARM_Dnn: [GSM, ...]}`` from the series matrix's sample titles."""
    header = {}
    with open(series_matrix_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(("!Sample_title", "!Sample_geo_accession")):
                key, *cells = line.rstrip("\n").split("\t")
                header[key] = [c.strip('"') for c in cells]
            if line.startswith("!series_matrix_table_begin"):
                break
    groups = {}
    for title, gsm in zip(
        header["!Sample_title"], header["!Sample_geo_accession"]
    ):
        m = re.fullmatch(r"WI38_RNA_PHARM_INHIB_(.+_D\d+)_REP\d+", title)
        if m:
            groups.setdefault(m.group(1), []).append(gsm)
    return groups


def load(geo_dir):
    geo_dir = Path(geo_dir)
    matrix = geo_dir / f"{ACCESSION}_series_matrix.txt"
    return GeneExpressionDataset.from_series_matrix(
        matrix,
        geo_dir / f"{ACCESSION}_platform.txt",
        sample_groups=sample_groups(matrix),
    )


def deltas(dataset):
    """``{arm: {day: Series over the reporter genes}}``."""
    return {
        arm: {
            day: dataset.delta(f"{group}_D{int(day):02d}", BASELINE)[GENES]
            for day in spec.QUERY_DAYS
        }
        for arm, group in ARM_GROUP.items()
    }


if __name__ == "__main__":
    dataset = load(sys.argv[1])
    log.info(
        "%d genes x %d samples; groups %s",
        *dataset.gene_expr.shape,
        {k: v for k, v in dataset.sample_groups.items() if "ETOPOSIDE" in k},
    )
    mine = deltas(dataset)
    theirs = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))[
        "log2_fold_change"
    ]
    worst = 0.0
    out = {}
    for arm in mine:
        for day in spec.QUERY_DAYS:
            for gene in GENES:
                a = float(mine[arm][day][gene])
                b = theirs[arm][str(day)][gene]
                worst = max(worst, abs(a - b))
                out.setdefault(arm, {}).setdefault(str(day), {})[gene] = a
                log.info(
                    "%-5s day %4.1f %-7s %+.6f  vivarium %+.6f  diff %.2e",
                    arm,
                    day,
                    gene,
                    a,
                    b,
                    abs(a - b),
                )
    log.info("largest |difference| over the 24 values: %.3e", worst)
    json.dump(
        {"log2_fold_change": out, "max_abs_diff": worst},
        open(sys.argv[3], "w", encoding="utf-8"),
        indent=1,
    )
