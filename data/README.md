# Data

Nothing in `data/` is committed. `make cohort` downloads everything from the CDC.

| Source | What | Access |
|---|---|---|
| [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) 2005–2014 | Demographics, examination, laboratory and questionnaire components (DEMO, BMX, BPX, GHB, TCHOL, HDL, BIOPRO, SMQ, DIQ, MCQ, BPQ) | Public use |
| [NCHS Linked Mortality Files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm) | Vital status and underlying cause of death through 2019-12-31 | Public use |

Downloads use the operating-system trust store (`truststore`), so they also work behind corporate
proxies that re-sign TLS certificates.
