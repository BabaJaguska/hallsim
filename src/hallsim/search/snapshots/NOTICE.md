# Index snapshots: sources and terms

Each `<name>_<date>.json.gz` here is a search index built from a public
repository on the date in its name, read by `hallsim.search.fetch` until
this machine has built its own. The package's MIT licence covers the code;
each snapshot stays under the terms of the repository it came from.

## PEtab benchmark collection — `petab_*.json.gz`

Per problem: its name, file names, the arms and timepoints its measurement
table states, observable ids, species annotation ids and a measurement
count. Built from <https://github.com/PEtab-dev/petab-benchmark-problems>.
Models and datasets in the collection carry the terms of their original
publications; none is included here.

BSD 3-Clause License

Copyright (c) 2020, Benchmarking-Initiative
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## EMBL-EBI Expression Atlas — `expression-atlas_*.json.gz`

The experiments listing as <https://www.ebi.ac.uk/gxa/json/experiments>
serves it, unchanged apart from compression: accession, description,
species, technology, factors, dates and array designs.

Licensed under the Creative Commons Attribution 4.0 International License
(<https://creativecommons.org/licenses/by/4.0/>), as stated at
<https://www.ebi.ac.uk/gxa/licence.html>. Credit: Expression Atlas in 2026:
enabling FAIR and open expression data through community collaboration and
integration (Nucleic Acids Research, 10 December 2025).
