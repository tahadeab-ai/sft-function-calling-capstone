# SFT Function Calling Capstone

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Base Model: Llama 3.2 3B](https://img.shields.io/badge/Model-Llama--3.2--3B-purple)](https://huggingface.co/unsloth/Llama-3.2-3B-bnb-4bit)
[![HF Adapter](https://img.shields.io/badge/🤗%20Adapter-sft--function--calling--qlora-yellow)](https://huggingface.co/tahadhiab/llama-3.2-3b-sft-function-calling-qlora)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook%20v5-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/tahadhiab/sft-function-calling-capstone)

End-to-end **QLoRA Supervised Fine-Tuning (SFT)** turning a Base Model (`unsloth/Llama-3.2-3B-bnb-4bit`) into a structured JSON function-calling model using `glaiveai/glaive-function-calling-v2`, executed on a single **NVIDIA Tesla T4 (14.562 GiB)** on Kaggle (`3,000 train / 300 val / 300 test`).

- **Hugging Face Adapter:** https://huggingface.co/tahadhiab/llama-3.2-3b-sft-function-calling-qlora
- **Kaggle Notebook:** https://www.kaggle.com/code/tahadhiab/sft-function-calling-capstone (Version 5)

## Pipeline

```mermaid
flowchart LR
    Data["glaive-function-calling-v2 (3,000 / 300 / 300)"] --> SFT["QLoRA SFT (r=16, alpha=32, Completion-Only)"]
    SFT --> Eval["Greedy Eval (n=300 Held-Out Test)"]
    Eval --> Hub["HF Adapter + Report.md + metrics.json"]
```

## Results (Held-Out Test Set, `n=300`)

| Metric | Before SFT (Base) | After SFT (`r=16, alpha=32`) | Change |
|---|---:|---:|---:|
| Valid JSON | 246/300 (82.0%) | 300/300 (100.0%) | +18.0% |
| Function Name Accuracy | 169/300 (56.3%) | 300/300 (100.0%) | +43.7% |
| Arguments Exact Match | 0/300 (0.0%) | 291/300 (97.0%) | +97.0% |
| Clean EOS Stop | 209/300 (69.7%) | 300/300 (100.0%) | +30.3% |

## Ablation (Validation Set, `n=300`)

| Run | Changed Variable | Peak VRAM | Runtime | Valid JSON | Func Name | Args Match |
|---|---|---:|---:|---:|---:|---:|
| Run 1 | `r=8, alpha=16` | 10.280 GiB | 20.50 min | 300/300 (100.0%) | 300/300 (100.0%) | 291/300 (97.0%) |
| **Run 2 (Selected)** | `r=16, alpha=32` | **8.767 GiB** | 24.27 min | 300/300 (100.0%) | 300/300 (100.0%) | **292/300 (97.3%)** |

## Quickstart (`transformers` + `peft`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "unsloth/Llama-3.2-3B-bnb-4bit"
ADAPTER_REPO = "tahadhiab/llama-3.2-3b-sft-function-calling-qlora"

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_cfg, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO)
model = PeftModel.from_pretrained(base, ADAPTER_REPO)
model.eval()
```

## Artifacts
- `SFT_Capstone_Function_Calling.ipynb` — Capstone notebook
- [`Report.md`](Report.md) — Technical report with real error analysis and all 5 rubric answers
- [`metrics.json`](metrics.json) — Real GPU telemetry, filtering funnel, splits, ablation, and test evaluation results
- `manifest.json` — Reproducibility manifest with model/dataset revision SHAs
- `lora_adapter/` — Winning QLoRA adapter weights (`109.27 MB`, also hosted on Hugging Face Hub)

## License

- **Training and evaluation code** is licensed under Apache-2.0.
- **Model weights and QLoRA adapters** are governed by the Llama 3.2 Community License because they derive from Meta’s Llama 3.2 Base model.

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
