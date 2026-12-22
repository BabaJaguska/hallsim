"""Stage: prepare the dataset. GSE248823 read with GEOparse.

    python prepare_data.py GEO_DIR OUT.json

Vivarium has no dataset reader, so this is by hand: download the series,
map transcript clusters to gene symbols from the platform's gene_assignment
string (first symbol named), average clusters per gene, and take the
difference of group means of the log2 values against the etoposide day 0.
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import GEOparse
import numpy as np
import pandas as pd

import spec

ACCESSION = "GSE248823"
GROUPS = {  # group -> sample-title pattern
    "ETOPOSIDE_D00": r"_ETOPOSIDE_D00_REP",
    "ETOPOSIDE_D07": r"_ETOPOSIDE_D07_REP",
    "ETOPOSIDE_D14": r"_ETOPOSIDE_D14_REP",
    "ETOPOSIDE_RAPA_D07": r"_ETOPOSIDE_RAPAMYCIN_D07_REP",
    "ETOPOSIDE_RAPA_D14": r"_ETOPOSIDE_RAPAMYCIN_D14_REP",
}
ARMS = {
    "DDIS": {7.0: "ETOPOSIDE_D07", 14.0: "ETOPOSIDE_D14"},
    "RAPA": {7.0: "ETOPOSIDE_RAPA_D07", 14.0: "ETOPOSIDE_RAPA_D14"},
}
BASELINE = "ETOPOSIDE_D00"
SYMBOL = re.compile(r"^[A-Z][A-Z0-9\-]{1,14}$")
ACC = re.compile(r"^(N[MRGCTWZP]_|X[MR]_|ENS[A-Z]*\d|OTTHUM|[A-Z]{1,2}\d{5,})")


def first_symbol(assignment):
    for field in re.split(r"\s*/{2,3}\s*", str(assignment)):
        if SYMBOL.match(field) and not ACC.match(field):
            return field
    return None


def main(geo_dir, out_json):
    t0 = time.perf_counter()
    gse = GEOparse.get_GEO(geo=ACCESSION, destdir=geo_dir, silent=True)
    t_read = time.perf_counter() - t0
    (gpl,) = gse.gpls.values()
    symbol = {
        str(i): s
        for i, a in zip(gpl.table["ID"], gpl.table["gene_assignment"])
        for s in [first_symbol(a)]
        if s
    }
    titles = {name: gsm.metadata["title"][0] for name, gsm in gse.gsms.items()}
    members = {
        g: sorted(n for n, t in titles.items() if re.search(p, t))
        for g, p in GROUPS.items()
    }
    assert all(len(v) == 2 for v in members.values()), members
    used = sorted({n for v in members.values() for n in v})
    expr = pd.DataFrame(
        {
            n: gse.gsms[n]
            .table.set_index(gse.gsms[n].table["ID_REF"].astype(str))["VALUE"]
            .astype(float)
            for n in used
        }
    )
    assert float(np.nanmax(expr.values)) < 30, "not on a log2 scale"
    genes = [g for g, *_ in spec.REPORTERS.items()]
    keep = expr.loc[[i for i in expr.index if symbol.get(i) in genes]]
    by_gene = keep.groupby(keep.index.map(symbol)).mean()
    n_clusters = keep.groupby(keep.index.map(symbol)).size().to_dict()
    base = by_gene[members[BASELINE]].mean(axis=1)
    out = {
        arm: {
            str(day): {
                g: float(by_gene.loc[g, members[grp]].mean() - base[g])
                for g in genes
            }
            for day, grp in days.items()
        }
        for arm, days in ARMS.items()
    }
    Path(out_json).write_text(
        json.dumps(
            dict(
                accession=ACCESSION,
                platform=gpl.name,
                samples=members,
                titles={n: titles[n] for n in used},
                clusters_per_gene=n_clusters,
                log2_fold_change=out,
            ),
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"read {ACCESSION} on {gpl.name} in {t_read:.0f} s: "
        f"{len(gse.gsms)} samples, {len(gpl.table)} clusters, "
        f"{len(symbol)} with a symbol; clusters per reporter {n_clusters}"
    )
    for arm, days in out.items():
        for day, row in days.items():
            print(
                f"{arm} day {day}: "
                + "  ".join(f"{g} {v:+.4f}" for g, v in row.items())
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
