# Dataset provenance

The SHA-256 fingerprints in the manifest identify the three supplied files,
including their original encoding and line endings. Each digest, byte length,
header and shape was computed locally. These measurements establish the
identity of the inputs used here. Publisher lineage, license identification, and
redistribution permission are separate claims.

| Supplied file | Candidate source | Assessment for the supplied copy |
| --- | --- | --- |
| FuelConsumptionCo2(2).csv | Natural Resources Canada fuel consumption ratings | Probable family. The 1,067 records all have model year 2014. The federal catalog distinguishes original historical ratings from ratings adjusted to the five-cycle procedure. The exact release, extraction, and any header changes are unverified. |
| drug200(2).csv | Teaching examples distributed as drug200 or DRUG1n | Unverified. The supplied header contains Age, Sex, BP, Cholesterol and Drug. A public six-column example includes Na_to_K. IBM's teaching material uses sodium and potassium information. Neither identifies who produced the supplied five-column copy or establishes a derivation. |
| cell_samples(2).csv | UCI Breast Cancer Wisconsin (Original) | Probable family. The UCI record describes 699 cases, nine predictive attributes, a sample identifier, a class and missing bare nuclei values. The supplied file uses abbreviated headers and has 16 literal question marks in BareNuc. Its repackaging history is unknown. |

## Evidence

- The Canadian government catalog lists the historical series and distinguishes the original two-cycle resource from adjusted ratings. [Natural Resources Canada catalog](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64) · [Original historical resource](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64/resource/29bcf157-9297-4d6a-9695-dfd816bc32ca)
- IBM's tutorial describes a sodium-to-potassium ratio. A third-party file documents the six-column layout as a comparison only. [IBM tutorial](https://www.ibm.com/docs/en/watsonx/saas?topic=tutorials-explore-graphs-drug-treatment) · [Six-column example](https://github.com/kvinlazy/Dataset/blob/master/drug200.csv)
- UCI identifies the historical breast cancer dataset and publishes CC BY 4.0 terms for its own release. [UCI dataset record](https://doi.org/10.24432/C5HP4Z)

## Reuse decision

For all three supplied files the exact upstream URL and attribution are unknown,
the license remains unidentified, and permission to redistribute remains
unverified. Candidate source links belong in this document. The manifest
reserves its source URL and attribution fields for verified lineage. Before
changing the decision, document the upstream artifact, any transformations,
attribution requirements and the applicable grant for the exact copy.

The drug input contains 12 repeated rows beyond the first and 11 distinct
feature profiles with multiple labels. The cancer input contains repeated sample
identifiers. The loader preserves these properties. Health-related data serve
only as historical educational benchmarks.
