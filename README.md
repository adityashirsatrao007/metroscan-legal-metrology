# MetroScan AI — Legal Metrology (Packaged Commodities) Rules, 2011 Compliance Checker

A local system that **scans product / label images**, extracts the
**MRP / price and other Legal Metrology fields** via OCR + a Hugging Face
pretrained model, and (in the next stage) **checks compliance** of the
packaged commodity against the Packaged Commodities Rules, 2011.

> Status of this build: the **image → MRP/field extraction** pipeline is
> working. The **compliance rule engine** (PASS/FAIL/REVIEW) is specified
> in Section 9 and is the part left to finish.

---

## 1. Problem Statement (given)

> Build a software system to check compliance of Packaged Commodities under
> the Legal Metrology (Packaged Commodities) Rules, 2011 by scanning
> products, images and labels.

This repo delivers the **scanning + price/field extraction** half and a
specification for the **compliance checking** half.

---

## 2. Pipeline (what the code does)

```
image.jpg
   │
   ├─ OCR layer      → Tesseract (offline)  OR  HF vision model (Qwen2-VL / TrOCR)
   │                   produces raw label text
   │
   ├─ LLM layer      → Hugging Face Qwen2-1.5B-Instruct reads the OCR text and
   │                   returns structured JSON (MRP, net qty, mfg date, etc.)
   │
   ├─ Validation     → context-aware regex (MRP must sit next to the "MRP"
   │                   keyword; kcal/nutrition numbers are rejected)
   │
   └─ Output         → extraction_results.json  +  console summary
```

The compliance engine (Section 9) consumes `extraction_results.json`.

---

## 3. Hardware / Prerequisites

| Component            | Minimum (CPU)              | Recommended (GPU)            |
|----------------------|----------------------------|------------------------------|
| RAM                  | 8 GB                       | 16 GB                        |
| VRAM                 | none (CPU mode)            | 6–8 GB for Qwen2-VL-2B       |
| Disk                 | ~3 GB (models)             | ~6 GB                        |
| Internet             | **required once** to download HF models | same               |
| OS                   | Linux / Windows / macOS    | Linux                        |

> ⚠️ If the machine is **offline**, only Tesseract OCR works. The Hugging
> Face models MUST be downloaded once with internet (Section 6).

---

## 4. Setup

### 4.1 Python environment

```bash
cd <this-folder>
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell)
. .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4.2 System dependency — Tesseract OCR

Tesseract is the offline OCR engine and is always used as a fallback.

- **Ubuntu/Debian:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr`
- **Fedora:** `sudo dnf install tesseract`
- **macOS:** `brew install tesseract`
- **Windows:** download installer from https://github.com/tesseract-ocr/tesseract/releases
  and add it to PATH (or set `TESSERACT_CMD`).

Verify:

```bash
tesseract --version
python -c "import pytesseract; print('pytesseract OK')"
```

---

## 5. `requirements.txt`

```text
torch
torchvision
transformers
accelerate
bitsandbytes
sentencepiece
pillow
pytesseract
qwen-vl-utils
huggingface_hub
```

> `qwen-vl-utils` is only needed if you use the Qwen2-VL vision model.
> `bitsandbytes` is only needed for 4-bit loading on small GPUs.

---

## 6. Hugging Face Models to Download

You need a **Hugging Face pretrained model**. Pick by hardware:

| Model                                                                 | Purpose                         | Size  | VRAM needed        | Use when |
|-----------------------------------------------------------------------|---------------------------------|-------|--------------------|---------|
| `Qwen/Qwen2-1.5B-Instruct`                                            | Structured field extraction     | ~3 GB | 4 GB (float16)     | Always (runs on CPU too) |
| `Qwen/Qwen2-VL-2B-Instruct`                                           | Direct image→text (best OCR)   | ~4.5 GB | 8 GB (or 4-bit on 4 GB) | GPU ≥ 6 GB |
| `microsoft/trocr-base-printed`                                        | Printed-text OCR               | ~0.5 GB | 2 GB              | Optional printed-OCR swap |
| `naver-clova-ix/donut-base-finetuned-cord-v2`                         | Receipt/label document OCR      | ~0.6 GB | 2 GB              | Optional document OCR |

**Direct links (open in browser):**
- https://huggingface.co/Qwen/Qwen2-1.5B-Instruct
- https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct
- https://huggingface.co/microsoft/trocr-base-printed
- https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2

### 6.1 Download method A — `huggingface-cli` (easiest)

```bash
pip install -U "huggingface_hub[cli]"

huggingface-cli download Qwen/Qwen2-1.5B-Instruct
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct
huggingface-cli download microsoft/trocr-base-printed
```

Models are cached in `~/.cache/huggingface/hub` and auto-found by the scripts.

### 6.2 Download method B — Python script (provided)

Run the helper that downloads everything at once:

```bash
python download_models.py
```

`download_models.py`:

```python
from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen2-1.5B-Instruct",
    "Qwen/Qwen2-VL-2B-Instruct",
    "microsoft/trocr-base-printed",
    "naver-clova-ix/donut-base-finetuned-cord-v2",
]

for m in MODELS:
    print("Downloading", m, "...")
    snapshot_download(m, repo_type="model")
print("All models downloaded.")
```

### 6.3 Login (only if a model is gated)

Most of the above are **not gated**, so no login is needed. If you ever hit a
gated-model wall:

```bash
huggingface-cli login   # paste your HF token from https://huggingface.co/settings/tokens
```

---

## 7. How to Run

Label images live in `data/images/`. To run extraction:

```bash
python extract_price.py
# optional: custom paths
python extract_price.py --input data/images --output data/results/extraction_results.json
```

The script will:
1. OCR every image in `data/images/` (Tesseract multi-variant),
2. send the OCR text to `Qwen/Qwen2-1.5B-Instruct` for structured extraction,
3. validate MRP against the OCR context,
4. print a per-image summary and write `data/results/extraction_results.json`.

Expected console tail:

```
  #   Product                             MRP        Qty     Origin
  ─────────────────────────────────────────────────────────────────
  1   ProV Select Indian Raisins         ₹179.00    200 g    India
  ...
  Results saved → data/results/extraction_results.json
```

### 7.1 Using the vision model directly (most accurate, GPU ≥ 6 GB)

If you want the model to **read the image itself** (no Tesseract), switch the
OCR layer to Qwen2-VL by editing `extract_price.py` to call
`Qwen/Qwen2-VL-2B-Instruct` with the prompt in Section 8.2. Recommended for
curved/reflective packaging where Tesseract is noisy.

On a 4 GB GPU, load it in 4-bit:

```python
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto",
    load_in_4bit=True,   # needs bitsandbytes
)
```

---

## 8. Prompts (copy-paste ready)

### 8.1 Field-extraction prompt (sent to Qwen2-1.5B with OCR text)

```
Extract Legal Metrology fields from this product label OCR text.
Return ONLY flat JSON.

Keys: MRP, MRP_currency, Net_Quantity, Unit_Sale_Price, Batch_No,
Manufacturing_Date, Best_Before, Country_of_Origin, Manufacturer,
Marketer, FSSAI_Lic_No, Product_Name, Category

Rules:
- MRP: ONLY the number directly after the "MRP" label. If "MRP" is not
  in the text, use null.
- Do NOT use numbers from "Calories", "kcal", "% Daily Value", or nutrition
  tables as MRP.
- Net_Quantity: number + unit from the "Net Weight" or "N.QTY" line.
- Use null for any field you cannot clearly identify.

OCR text:
\"\"\"
{ocr_text}
\"\"\"

JSON:
```

### 8.2 Vision prompt (sent to Qwen2-VL with the image)

```
Read ALL text on this product label. Transcribe every word, number and
symbol exactly. Focus on: MRP (max retail price), net weight/quantity,
batch number, manufacturing date, best-before date, manufacturer name,
country of origin, FSSAI license number. Output the raw text.
```

---

## 9. Compliance Rule Engine (the part to finish)

Full specification lives in **[`docs/compliance_rules.md`](docs/compliance_rules.md)**.
In short: consume `data/results/extraction_results.json` and emit
**PASS / FAIL / REVIEW** per rule from the Packaged Commodities Rules, 2011:

1. **MRP declared** — `MRP` present and numeric.
2. **MRP wording** — contains "Max Retail Price incl. of all taxes" (or equivalent).
3. **MRP font height** — ≥1 mm for net qty ≤1 kg, scaling with size (needs
   image measurement → mark REVIEW if unverifiable).
4. **Net quantity + unit** declared (e.g. `200 g`).
5. **Month & year of manufacture/packing** present.
6. **Best-before / use-by** present where applicable.
7. **Country of origin** mandatory for imports.
8. **Importer name + address** mandatory for imported goods.
9. **Manufacturer / packer / marketer name + address** present.
10. **Consumer complaint / contact** present.
11. **FSSAI / License number** present for food.
12. **Unit Sale Price (USP)** declared where applicable.

Output a per-image report (JSON + PDF) with one verdict per rule. REVIEW is
correct when a photo cannot prove a physical/legal requirement (font height,
exact address completeness).

---

## 10. Known Issues & Fixes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `OOM` loading Qwen2-VL on 4 GB GPU | model too big | use `load_in_4bit=True`, or use Tesseract+Qwen2-1.5B on CPU |
| Qwen2-0.5B returns garbage JSON | model too small | use `Qwen2-1.5B-Instruct` minimum |
| MRP shows a `kcal` value (e.g. 157, 348.7) | LLM misreads nutrition table | context-aware validation in `extract_price.py` already rejects this; keep it |
| `No route to host` on EasyOCR/PaddleOCR | offline / firewall | these need internet to fetch weights; use Tesseract + HF models instead |
| TrOCR `Couldn't instantiate backend tokenizer` | transformers 5.x fast-tokenizer issue | pin `transformers==4.44.0`, or use Tesseract/Qwen2-VL instead |
| Tesseract text garbled on curved packs | photo of non-flat surface | crop the price-stamp region, or use Qwen2-VL directly on the image |

---

## 11. File Structure

```
metroscan-legal-metrology/
├── README.md                  # this file (setup, models, prompts, spec)
├── requirements.txt           # python deps
├── download_models.py         # one-shot Hugging Face model downloader
├── extract_price.py           # OCR + HF LLM extraction pipeline
├── .gitignore
├── LICENSE
├── data/
│   ├── images/                # input label images (6 samples)
│   └── results/
│       └── extraction_results.json   # output (per-image fields)
└── docs/
    └── compliance_rules.md    # full compliance rule-engine spec (Section 9)
```

---

## 12. TODO for the person finishing this

1. Implement the rule engine from `docs/compliance_rules.md` →
   `compliance_check.py` (reads `data/results/extraction_results.json`,
   writes `data/results/compliance_report.json` + optional PDF).
2. Generate PDF report from results.
3. (Optional) Web UI / FastAPI `/docs` like the original METROSCAN spec.
4. (Optional) Replace Qwen2-1.5B with a fine-tuned NER model for higher accuracy.
```
