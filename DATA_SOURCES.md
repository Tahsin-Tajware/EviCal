# Data sources

All data are public. None are redistributed in this repository: download them from the sources below and follow each
provider's terms. Files were downloaded on 7 and 8 October 2026 and recorded with SHA-256 hashes. The Orphanet file was
downloaded on 17 October 2026, after the construction rule of the external benchmark (protocol P10a) had been frozen.

## Resources used by EviCal and the baselines

| Resource | Version used | Use | Where to get it | Reference |
|---|---|---|---|---|
| GenCC | export of 7 October 2026 (licence CC0 1.0) | associations of the development benchmark | https://thegencc.org/download | doi:10.1016/j.gim.2022.04.017 |
| Orphanet | `en_product6.xml`, 23 June 2026 (licence CC BY 4.0) | associations of the external benchmark | https://www.orphadata.com/data/xml/en_product6.xml | https://sciences.orphadata.com/genes/ |
| HGNC | October 2026 | universe of 19,298 protein-coding genes | https://www.genenames.org/download/ | doi:10.1093/nar/gkac888 |
| MONDO | 1 September 2026 | disease identifiers and relations | https://github.com/monarch-initiative/mondo/releases | doi:10.1101/2022.04.13.22273750 |
| HPO and its annotations | 2 September 2026 | phenotype profiles, information content | https://github.com/obophenotype/human-phenotype-ontology/releases | doi:10.1093/nar/gkaa1043 |
| MGI | October 2026 | mouse phenotypes, human–mouse orthology | https://www.informatics.jax.org/downloads/reports/ | doi:10.1093/genetics/iyae031 |
| uPheno | 12 October 2025 | shared human–mouse phenotype classes | https://obofoundry.org/ontology/upheno.html | doi:10.1093/genetics/iyaf027 |
| BioGRID | 5.0.256 | physical protein interactions | https://downloads.thebiogrid.org/BioGRID/Release-Archive/ | doi:10.1002/pro.3978 |
| gnomAD | v2.1.1 | constraint scores | https://storage.googleapis.com/gcp-public-data--gnomad/release/2.1.1/constraint/gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz | doi:10.1038/s41586-020-2308-7 |
| GTEx | v8 | tissue expression (median TPM) | https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz | doi:10.1126/science.aaz1776 |
| Ensembl BioMart | October 2026 | paralogues and sequence identity | https://www.ensembl.org/biomart | doi:10.1093/nar/gkac958 |
| ESM-2 | `facebook/esm2_t33_650M_UR50D` | protein-embedding neighbours | https://huggingface.co/facebook/esm2_t33_650M_UR50D | doi:10.1126/science.ade2574 |
| SapBERT | `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` | semantic neighbours of profiles | https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext | doi:10.18653/v1/2021.naacl-main.334 |
| GA4GH phenopacket-store | 0.1.27 and later additions | patient profiles | https://github.com/monarch-initiative/phenopacket-store | doi:10.1016/j.xhgg.2024.100371 |
| RareBench | HMS, LIRICAL, MME, RAMEDIS (`data.zip`) | patient cases with a disease label | see the RareBench paper | doi:10.1145/3637528.3671576 |

## Compared methods and tools

| Method or tool | Version | How it was used | Source | Reference |
|---|---|---|---|---|
| MiGCN | commit 645b2bd | re-implemented (`model.py`) and re-evaluated on its own OMIM benchmark (P1) | https://github.com/biomed-AI/MiGCN | doi:10.1016/j.compbiomed.2024.108048 |
| Cardigan | authors' Python code | adapted to our inputs; the adaptation is not redistributed (CC BY-NC 4.0) | https://paccanarolab.org/cardigan | doi:10.1371/journal.pcbi.1007078 |
| IDLP | authors' MATLAB code | adapted to our inputs; the adaptation is not redistributed (no licence) | https://github.com/nkiip/IDLP | doi:10.1186/s12859-018-2040-6 |
| INDIGENA | commit 4fac38e | run unchanged with its authors' code (exploratory) | https://github.com/bio-ontology-research-group/indigena | doi:10.1093/bioinformatics/btag325 |
| Exomiser | 14.0.0, data release 2406 | external tool, run with its human disease data switched off and in full; the full version's knowledge contains the test associations | https://github.com/exomiser/Exomiser | doi:10.1038/nprot.2015.124 |
| Phen2Gene | 1.1.0 (knowledge base 1.1.0) | external tool; its knowledge contains the test associations | https://github.com/WGLab/Phen2Gene | doi:10.1093/nargab/lqaa032 |

## Historical tests (protocols P15 and P15b)

The historical tests rebuilt every model from the knowledge of October 2019, using:
- the Exomiser phenotype data release 1909 (https://data.monarchinitiative.org/exomiser/data/1909_phenotype.zip);
- HPO release 2019-09-06;
- BioGRID 3.5.176.

The notebooks download these files.
