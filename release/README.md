---
library_name: transformers
license: apache-2.0
base_model:
- Qwen/Qwen3.5-9B
pipeline_tag: text-generation
tags:
- structured-output
- json
- information-extraction
- long-context
---

# interfaze-extract-9b

A fine-tune of [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) for long-context JSON extraction, built for the Interfaze System-1 Extraction Challenge (BLR 2026). Given a document, a question and a JSON schema, it returns one JSON object that matches the schema.

- **Parameters:** 8.95B. The vision encoder was removed, so the model is text-only (`Qwen3_5ForCausalLM`). Image documents must be given as OCR text.
- **Training:** LoRA (r 64, α 128) on attention, MLP and linear-attention projections, then merged. 250 steps, about 4,000 examples, 8×H100, Axolotl.
- **Thinking:** off by default, so a plain chat-completions request returns the JSON directly.
- **Chat template:** adds computed reference figures for three document types. See [Chat template: reference calculations](#chat-template-reference-calculations-disclosure) below.

## Usage

```bash
vllm serve CodeMan62/interfaze-extract-9b --max-model-len 65536
```

```python
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
user = (f"Context:\n{document}\n\nQuestion: {question}\n\n"
        f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}")
resp = client.chat.completions.create(
    model="CodeMan62/interfaze-extract-9b",
    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
    response_format={"type": "json_object"}, temperature=0, max_tokens=2048)
print(json.loads(resp.choices[0].message.content))
```

Tested with vLLM 0.35.0. The reference figures are only added when the user message uses the `Context: ... Question: ...` layout shown above.

## Results

**Challenge practice set and held-out dev set.** The practice set is [interfaze-ai/system-one-extraction](https://huggingface.co/datasets/interfaze-ai/system-one-extraction), 130 documents in the same format as the challenge's hidden set. The dev set is our own synthetic set, not used for training, with layouts and phrasing that differ from the practice set. The template's parsers were developed on the practice documents; the dev set was used to check them. Overall is the challenge metric (the mean of six SOB metrics), count-weighted across modalities.

| | Practice overall | Practice value accuracy, text / image / audio | Dev overall |
|---|---|---|---|
| Fine-tuned model, plain chat template | 0.7726 | 0.904 / 0.696 / 0.535 | 0.8198 |
| **Fine-tuned model + reference calculations (this repo)** | **0.9020** | **0.990 / 0.939 / 0.535** | **0.8744** |

Every response was valid JSON on both sets.

**Public SOB, full test set** ([interfaze-ai/sob](https://huggingface.co/datasets/interfaze-ai/sob): 5,000 text, 209 image, 115 audio). Overall **0.8554** with the leaderboard weighting; the base Qwen3.5-4B scored 0.8361 on the same harness. Value accuracy was 0.815 / 0.551 / 0.170 and valid JSON 98.3% / 88.2% / 82.5% (text / image / audio). The reference calculations were added to none of these 5,324 prompts, so this measures the fine-tuned model alone on document types it was not trained on.

**Latency.** vLLM OpenAI server, one request at a time, `json_object`, 60 practice documents:

| GPU | Mean | Median | p90 |
|---|---|---|---|
| RTX PRO 6000 Blackwell | 2.12 s | 1.91 s | 3.11 s |
| H100 | 1.21 s | 1.08 s | 1.81 s |
| L40S | 3.99 s | 3.67 s | 5.72 s |

## Training data

All training data is synthetic or derived from non-SOB sources. **No SOB data and no practice-set documents were used for training.**

- Generated documents in the challenge's domains: purchase-order email threads, GST invoices and bank statements (as OCR-style text), and order/support call and meeting transcripts. Each comes with schema-based questions and computed ground truth.
- Schema-extraction tasks over HotpotQA training contexts, labelled by a larger teacher model. Every context that also appears in SOB was removed.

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

**Why:** the challenge harness sends `response_format: json_object` with no template arguments and parses the output as strict JSON, which leaves no room for a reasoning scratchpad. Arithmetic over 100+ OCR'd rows was the main error source of the fine-tuned model: about 90% of its wrong image-modality values.

**Limits:** the parsers were developed on the practice documents, so the practice-set gain is optimistic. The dev-set gain (0.8198 → 0.8744) is the fairer estimate, though the dev set was also used to check the parsers. A layout that parses wrongly can produce a wrong figure, which the model tends to copy. Invoice and email figures are skipped when parsing fails. Statement figures are added whenever at least three transactions parse. Rendering the template takes about 35 ms per document. Audio transcripts get no reference figures, and audio remains the weakest modality.
