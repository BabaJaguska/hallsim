"""Stage: can the models be composed? Annotation overlap, by hand.

    python annotation_overlap.py MODEL_DIR

Collects every identifiers.org / MIRIAM resource on every species (with
its qualifier) using libsbml, and lists identifiers that two models share.
"""

import sys
from collections import defaultdict
from pathlib import Path

import libsbml

MODELS = {
    "dp14": "BIOMD0000000582",
    "gz06": "BIOMD0000000157",
    "p07": "BIOMD0000000105",
}
QUAL = {
    libsbml.BQB_IS: "is",
    libsbml.BQB_HAS_PART: "hasPart",
    libsbml.BQB_IS_VERSION_OF: "isVersionOf",
    libsbml.BQB_IS_ENCODED_BY: "isEncodedBy",
    libsbml.BQB_HAS_VERSION: "hasVersion",
    libsbml.BQB_IS_HOMOLOG_TO: "isHomologTo",
    libsbml.BQB_HAS_PROPERTY: "hasProperty",
}


def identifier(uri):
    tail = (
        uri.replace("http://identifiers.org/", "")
        .replace("https://identifiers.org/", "")
        .replace("urn:miriam:", "")
    )
    return tail.replace("%3A", ":").replace("/", ":", 1).lower()


def species_annotations(path):
    model = libsbml.readSBML(str(path)).getModel()
    out = defaultdict(list)
    for sp in model.getListOfSpecies():
        for i in range(sp.getNumCVTerms()):
            term = sp.getCVTerm(i)
            if term.getQualifierType() != libsbml.BIOLOGICAL_QUALIFIER:
                continue
            q = QUAL.get(term.getBiologicalQualifierType(), "other")
            for j in range(term.getNumResources()):
                out[identifier(term.getResourceURI(j))].append(
                    (sp.getId(), sp.getName(), q)
                )
    return model.getNumSpecies(), out


def main(model_dir):
    tables = {}
    for name, bm in MODELS.items():
        n, ann = species_annotations(Path(model_dir) / f"{bm}.xml")
        annotated = {s for hits in ann.values() for s, _, _ in hits}
        tables[name] = ann
        print(
            f"{name}: {n} species, {len(annotated)} carry an annotation, "
            f"{len(ann)} distinct identifiers"
        )
    names = list(tables)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sorted(set(tables[a]) & set(tables[b]))
            print(f"\n{a} and {b}: {len(shared)} shared identifiers")
            for ident in shared:
                left = ", ".join(f"{s} ({q})" for s, _, q in tables[a][ident])
                right = ", ".join(f"{s} ({q})" for s, _, q in tables[b][ident])
                print(f"   {ident}:  {a}: {left[:110]}  |  {b}: {right[:110]}")


if __name__ == "__main__":
    main(sys.argv[1])
