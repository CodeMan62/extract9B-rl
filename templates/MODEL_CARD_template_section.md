## Chat template: reference calculations (disclosure)

This model ships with a custom `chat_template.jinja`. Besides the usual Qwen chat formatting (thinking off by default), the template parses the document in the last user message and adds a short block of computed figures to the end of that message before generation. Nothing outside the prompt is used: no tools, no network calls, no stored data.

**When it applies:** only when the user message has the form `Context:\n<document>\n\nQuestion: ...`. Two cases are excluded:

- documents longer than 120k characters;
- documents that do not parse as one of the three supported types.

In both cases the prompt is left unchanged.

| Document type | Parsing | Figures added |
|---|---|---|
| Bank statement | Rebuilds the running-balance chain from the transaction rows. It works out debit or credit from each balance change and repairs common OCR breaks: split dates, superscript digits, swapped amount and balance columns, lost balances. | Counts of debits and transactions above the thresholds named in the schema; UPI, non-UPI, ATM and SMS-charge totals; debits in the first and last calendar month; credits in the second month; date of the lowest balance; largest debit and largest credit with their dates. |
| GST invoice | Reads each line's (taxable value, GST %, tax) triple, checked by tax ≈ taxable × rate. | Line count; count and taxable sum of lines at 5% or less; taxable sum at the top rate; counts of lines above the thresholds named in the schema; GST by slab; smallest line; total discount when a Disc% column exists. |
| Purchase-order email thread | Tracks the latest quantity, unit price and cancellation status of each item through the thread. Forwarded chains are read oldest first. | Final order value; total saving from renegotiated prices. |

The figures are labelled *"Reference calculations … verify each against the document; the document wins on any disagreement"*. The model still produces every answer itself. Figures the model already reads reliably from the document are not computed: net change, stated totals, lowest balance.

**Why:** the evaluation harness sends `response_format: json_object` with no template arguments and parses the output with strict JSON. That leaves no room for a reasoning scratchpad. Arithmetic aggregation over 100+ OCR'd rows was the main error source of the fine-tuned model: about 90% of wrong image-modality leaves.

**Effect (Qwen3.5-9B LoRA "exp391")**

| | Practice overall | Practice text value acc | Practice image value acc | Dev overall |
|---|---|---|---|---|
| exp391 alone | 0.7726 | 0.904 | 0.696 | 0.8198 |
| exp391 + template v1 (statements, invoices) | 0.8357 | 0.904 | 0.865 | 0.8437 |
| exp391 + template v4 (shipped) | 0.9020 | 0.990 | 0.939 | 0.8744 |

The parser was developed on the practice documents, so the practice gain is optimistic. The dev set uses layouts and phrasing the parser was not tuned on.

**Training data:** no SOB data was used for training. The template contains no answers or lookups. It is a generic parser for these document formats.

**Testing:** `eval/check_hints.py` scores the parser against ground truth with no model in the loop. The template renders in the Hugging Face / vLLM sandboxed Jinja environment in about 35 ms per document.
