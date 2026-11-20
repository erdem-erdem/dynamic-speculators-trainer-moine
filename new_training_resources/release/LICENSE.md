# License

This dataset is a derived collection of prompts from public datasets. It has no single license: **each row keeps the
license of the dataset it comes from**, given in the row's `license` column. Use of a row must follow that license
(and the source dataset's terms of use).

| `license` value | Source datasets | Rows |
|---|---|---:|
| `apache-2.0` | AI-MO/NuminaMath-1.5, xywang1/OpenCharacter, seeklhy/SynSQL-2.5M, InternLM/Lean-Workbook, nllg/DaTikZ-V4 | 710,597 |
| `llama3.1` | Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered, Magpie-Align/Magpie-Llama-3.1-Pro-500K-Filtered (Llama 3.1 Community License) | 176,594 |
| `mit` | ise-uiuc/Magicoder-OSS-Instruct-75K | 74,391 |
| `odc-by` | allenai/tulu-3-sft-personas-instruction-following, allenai/tulu-3-sft-personas-code | 61,010 |
| `cc-by-nc-4.0` | KodCode/KodCode-V1 — **non-commercial** | 131,480 |
| `cc-by-nc-sa-4.0` | MegaScience/TextbookReasoning — **non-commercial, share-alike** | 180,008 |

Rows with `cc-by-nc-4.0` or `cc-by-nc-sa-4.0` may not be used commercially; drop them for a commercially usable
subset. Prompt templates and selection metadata added by this collection (template wording, `topic_cluster`,
`near_copy`, `quality_score`, `sample_order`, and the other derived columns) are provided under Apache-2.0.
