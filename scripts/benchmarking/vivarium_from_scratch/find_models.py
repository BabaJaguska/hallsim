"""Stage 1: find and download the models, using BioModels' own REST API.

Vivarium ships no model search for this purpose, so this is what a user
does by hand: type a text query at BioModels, read the hit list, download
the SBML. Nothing here inspects what a species does in a rate law.
"""

import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.ebi.ac.uk/biomodels"
QUERIES = {
    "BIOMD0000000582": "senescence mTOR mitochondrial dysfunction",
    "BIOMD0000000157": "p53 Mdm2 oscillations",
    "BIOMD0000000105": "ubiquitin proteasome protein aggregation ageing",
}


def get(url):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def search(query, n=50):
    q = urllib.parse.quote(query)
    url = f"{API}/search?query={q}&numResults={n}&format=json"
    return json.loads(get(url))


def download(model_id, out_dir):
    files = json.loads(get(f"{API}/model/files/{model_id}?format=json"))
    name = files["main"][0]["name"]
    url = (
        f"{API}/model/download/{model_id}?filename={urllib.parse.quote(name)}"
    )
    path = out_dir / f"{model_id}.xml"
    path.write_bytes(get(url))
    return path, name


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model_id, query in QUERIES.items():
        t0 = time.perf_counter()
        hits = search(query)
        ids = [m["id"] for m in hits.get("models", [])]
        rank = ids.index(model_id) + 1 if model_id in ids else None
        path, name = download(model_id, out_dir)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        print(
            f"{model_id}: query {query!r} -> {hits.get('matches')} matches, "
            f"wanted model at rank {rank} of the first {len(ids)}; "
            f"downloaded {name} ({path.stat().st_size} bytes, "
            f"sha256 {sha[:16]}) in {time.perf_counter() - t0:.1f} s"
        )
        print(
            "   first five hits:",
            [(m["id"], m["name"][:50]) for m in hits.get("models", [])[:5]],
        )


if __name__ == "__main__":
    main(sys.argv[1])
