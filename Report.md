# SFT Capstone Report: From a Base Model to Function Calling

**Author:** Taha Dhiab | **Track 1:** Fine-Tuning (AI Engineering Workflow v2.0 Lean)  
**Base Model:** `unsloth/Llama-3.2-3B-bnb-4bit` (`cd129a0e0b128fe4fb01e1bdca5e9af6a0c9a5d6`)  
**Dataset:** `glaiveai/glaive-function-calling-v2` (`e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`)  
**Adapter Repo:** https://huggingface.co/tahadhiab/llama-3.2-3b-sft-function-calling-qlora  
**Hardware:** Single NVIDIA Tesla T4 (14.562 GiB VRAM, `CUDA_VISIBLE_DEVICES=0`), `unsloth+trl`, `seed=42`

---

## 1. Data Engineering, Splits & Loss Masking

From **112,960** raw rows in `glaiveai/glaive-function-calling-v2`, strict single-turn / single-tool / single-call filtering removed 49,742 (`no_function_call`), 29,052 (`multi_turn_conversation`), 19,608 (`multiple_function_calls`), 3,829 (`not_exactly_one_tool_schema`), 1,021 (`multi_turn_assistant`), 1 (`malformed_or_ambiguous_function_call`), and 1 (`arguments_not_dict`), retaining **9,706** clean rows. Exact deduplication removed **3,993** duplicates (0 whitespace-normalized duplicates), leaving **5,713** unique examples (token length min=55, median=183.0, p95=304.4, max=507; `MAX_LENGTH=768`, 0 excluded).

Disjoint splits (`seed=42`): **Train = 3,000 | Val = 300 | Test = 300**. All SHA-256 fingerprint disjoint assertions passed with **0** identical prompt overlaps across all split pairs. Completion-only loss masking (`-100` on prompt and padding, real token IDs on completion + `<|end_of_text|>`, ID `128001`) was verified programmatically.

---

## 2. Results Summary (Real GPU Execution, `n=300` Held-Out Test)

| Metric (Held-Out Test, `n=300`) | Before SFT (Base Model) | After SFT (`r=16, alpha=32`) | Change |
|---|---:|---:|---:|
| Valid JSON | 246/300 (82.0%) | 300/300 (100.0%) | +18.0% |
| Function Name Accuracy | 169/300 (56.3%) | 300/300 (100.0%) | +43.7% |
| Arguments Exact Match | 0/300 (0.0%) | 291/300 (97.0%) | +97.0% |
| Clean EOS Stop | 209/300 (69.7%) | 300/300 (100.0%) | +30.3% |

**Base Model Failure Breakdown (`n=300`):** `Wrong argument value or type: 169`, `Wrong or hallucinated function name: 77`, `JSON syntax error: 54`.

**Controlled Ablation (Option C — LoRA Rank on Validation, `n=300`):**

| Run | Changed Variable | Peak VRAM | Runtime | Valid JSON | Func Name | Args Match |
|---|---|---:|---:|---:|---:|---:|
| Run 1 (`r=8`) | `r=8, alpha=16` | 10.280 GiB | 20.50 min (1,229.9s) | 300/300 (100.0%) | 300/300 (100.0%) | 291/300 (97.0%) |
| **Run 2 (`r=16`)** | `r=16, alpha=32` | **8.767 GiB** | 24.27 min (1,456.2s) | 300/300 (100.0%) | 300/300 (100.0%) | **292/300 (97.3%)** |

Selected adapter: **`r=16 (alpha=32)`** (`24,313,856 / 3,237,063,680` trainable params = **0.7511%**, final train loss `0.0105`, epoch eval losses `[0.0055, 0.0037]`, saved adapter size **109.27 MB**). Post-SFT EOS sanity check passed (`stopped_on_eos=True`, `generated_tokens=37 < 256`).

---

## 3. Post-SFT Error Analysis (`9/300` Errors — All `Wrong argument value or type`)

1. **Test #23 (`generate_barcode`):** Ref `"barcode_type": "QR"` vs Pred `"barcode_type": "QR code"` (format/enum phrasing mismatch).
2. **Test #60 (`book_flight`):** Ref `"departure_date": "2022-06-15", "return_date": "2022-06-30"` vs Pred `"departure_date": "15th June", "return_date": "30th June"` (date normalization failure).
3. **Test #170 (`get_news_feed`):** Ref `"num_articles": 10` vs Pred `"num_articles": 5` (default/numeric value hallucination).
4. **Test #189 (`calculate_discounted_price`):** Ref `[{"discount_percentage": 20, "additional_savings": 10}]` vs Pred `[{"discount_percentage": 20}, {"additional_savings": 10}]` (nested object split across two array entries).

---

## 4. Answers to the 5 Rubric Questions

1. **Base Model vs. Instruct Model:** Because `Llama-3.2-3B-bnb-4bit` is a Base Model without native chat/tool-calling alignment, we use a custom structured prompt (`### Tools: ... ### User: ... ### Function Call:`) and train it to emit canonical JSON followed by `<|end_of_text|>`. Before SFT, it stopped cleanly only 209/300 times (69.7%), hallucinated `"parameters"` instead of `"arguments"` (Test #0), emitted REST-style `{"method": "POST"}` loops up to 256 tokens (Test #1), and answered directly with a recipe inside JSON (Test #2).
2. **Why Training Loss Is Not Enough:** Final train loss was `0.0105` (eval loss `0.0037`), which cannot distinguish exact canonical values from near-misses like `"QR code"` vs `"QR"` or `"15th June"` vs `"2022-06-15"`. Only programmatic execution of our evaluator caught all 9/300 argument mismatches and confirmed the Base Model's 0/300 exact match despite 82.0% valid JSON.
3. **Observed Limits of SFT:** Even at 100% Valid JSON and 100% Function Name accuracy, 9/300 test errors persisted — all subtle semantic/formatting errors (`Wrong argument value or type`), including date normalization (`#60`), numeric hallucination (`#170`), enum wording (`#23`), and nested array-of-objects structure (`#189`).
4. **Conceptual Bridge to RL (GRPO & DPO):** Using our deterministic evaluator as a verifier, a **GRPO reward** can sum: `+1.0` valid JSON + `+1.0` exact function name + `+2.0` exact normalized arguments + `+0.5` clean EOS stop. For **DPO**, `(chosen, rejected)` pairs contrast SFT-correct JSON against real failure modes (e.g., `"15th June"` vs `"2022-06-15"`, `"parameters"` vs `"arguments"`, or non-EOS loops). Positive-only SFT data cannot teach no-tool abstention because the model never sees examples where refusing to call a tool is the right target.
5. **From Function Calling to an Agent:** Production agents wrap the model in a loop: (a) parse the emitted JSON, (b) validate against the JSON schema, (c) execute the tool safely with timeouts/sandboxing, (d) inject the tool result back into context, (e) generate the final user-facing answer, and (f) handle malformed JSON, invalid names, or runtime errors gracefully with structured retry/fallback logic.
