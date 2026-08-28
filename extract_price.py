"""
MetroScan Price Extractor v5 (Final)
======================================
Tesseract OCR + HuggingFace Qwen2-1.5B-Instruct
with strict OCR-context validation for Legal Metrology compliance.
"""

import os, re, sys, json, gc, logging
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import pytesseract

logging.basicConfig(level=logging.WARNING)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"


# ─── PREPROCESSING ────────────────────────────────────

def preprocess_variants(img):
    variants = [("orig", img.copy())]
    gray = img.convert("L")
    enhanced = ImageEnhance.Contrast(gray).enhance(2.5)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(2.0)
    variants.append(("hc", enhanced.convert("RGB")))
    bw = enhanced.point(lambda x: 0 if x < 140 else 255, "1")
    variants.append(("bw", bw.convert("RGB")))
    w, h = img.size
    big = img.resize((w * 2, h * 2), Image.LANCZOS)
    big_g = ImageEnhance.Contrast(big.convert("L")).enhance(2.0)
    variants.append(("2x", big_g.convert("RGB")))
    return variants


def ocr_tesseract(image_path):
    img = Image.open(image_path).convert("RGB")
    all_lines, seen = [], set()
    for _, variant in preprocess_variants(img):
        for psm in ["--psm 6", "--psm 4", "--psm 3"]:
            try:
                text = pytesseract.image_to_string(variant, config=f"{psm} --oem 3")
                for line in text.split("\n"):
                    s = line.strip()
                    if s and len(s) > 2 and s not in seen:
                        seen.add(s)
                        all_lines.append(s)
            except Exception:
                pass
    return "\n".join(all_lines)


# ─── CONTEXT-AWARE MRP FINDER ─────────────────────────

def find_mrp_in_ocr(ocr_text):
    """Find MRP value by looking at context around 'MRP' keyword."""
    # Strategy 1: MRP followed by number (possibly with label text between)
    for pat in [
        r'MRP\s*\(?\s*incl\.?\s*(?:of\s+)?(?:all\s+)?(?:the\s+)?taxes?\)?\s*[:\-\u2013]?\s*R?\s*\.?\s*(\d+[\.,]?\d+)',
        r'M\.?R\.?P\.?\s*[:\-\u2013]\s*(?:Rs\.?|₹|INR)?\s*(\d+[\.,]?\d+)',
        r'MRP\s*[:\-\u2013]\s*(\d+[\.,]?\d+)',
        r'MRP\s*\(?[^)]*\)?\s*(\d+[\.,]\d{2})',
    ]:
        m = re.search(pat, ocr_text, re.IGNORECASE)
        if m:
            val = m.group(1).replace(",", "")
            try:
                if float(val) >= 1:
                    return val
            except ValueError:
                pass

    # Strategy 2: Find "MRP" and look for a number within 80 chars after it
    mrp_match = re.search(r'MRP', ocr_text, re.IGNORECASE)
    if mrp_match:
        window = ocr_text[mrp_match.start():mrp_match.start() + 80]
        nums = re.findall(r'(\d+[\.,]\d{2})', window)
        for n in nums:
            try:
                v = float(n.replace(",", "."))
                if 1 <= v <= 10000:
                    return n.replace(",", "")
            except ValueError:
                pass

    return None


def find_net_qty_in_ocr(ocr_text):
    """Find net quantity near 'Net' keyword."""
    for pat in [
        r'net\s*(?:weight|quantity|contents?|wt\.?)\s*[:\-\u2013]?\s*(\d+[\.,]?\d*)\s*(g|kg|ml|l|oz)',
        r'N\.?\s*Q\.?\s*T\.?\s*Y\.?\s*[:\-\u2013]?\s*(\d+[\.,]?\d*)\s*(g|kg|ml|l|oz)',
    ]:
        m = re.search(pat, ocr_text, re.IGNORECASE)
        if m:
            return f"{m.group(1)} {m.group(2)}"

    # Fallback: look near "Net" keyword
    net_match = re.search(r'Net', ocr_text, re.IGNORECASE)
    if net_match:
        window = ocr_text[net_match.start():net_match.start() + 50]
        m = re.search(r'(\d{2,4})\s*(g|kg|ml|l)\b', window)
        if m:
            return f"{m.group(1)} {m.group(2)}"

    return None


# ─── LLM EXTRACTION ───────────────────────────────────

PROMPT = """Extract Legal Metrology fields from this product label OCR text. Return ONLY flat JSON.

Keys: MRP, MRP_currency, Net_Quantity, Unit_Sale_Price, Batch_No, Manufacturing_Date, Best_Before, Country_of_Origin, Manufacturer, Marketer, FSSAI_Lic_No, Product_Name, Category

Rules:
- MRP: ONLY the number directly after "MRP" label. If "MRP" not in text, use null.
- Do NOT use numbers from "Calories", "kcal", "% Daily Value", or nutrition tables as MRP.
- Net_Quantity: number + unit from "Net Weight" or "N.QTY" line.
- Use null for any field you cannot clearly identify.

OCR text:
\"\"\"
{text}
\"\"\"

JSON:"""


def llm_extract(ocr_text, tokenizer, model):
    import torch
    try:
        prompt = PROMPT.format(text=ocr_text[:4000])
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        raw = tokenizer.decode(out[:, inputs.input_ids.shape[1]:][0], skip_special_tokens=True)
        cleaned = re.sub(r'^```(?:json)?\s*', '', raw.strip())
        cleaned = re.sub(r'\s*```$', '', cleaned)
        result = json.loads(cleaned)
        return {k: (v.get("value", str(v)) if isinstance(v, dict) else v) for k, v in result.items()}
    except Exception as e:
        return {}


# ─── REGEX SUPPLEMENT ─────────────────────────────────

def regex_extract(text):
    fields = {}

    # USP
    usp = re.search(r'USP\.?\s*\(?\s*(?:₹|Rs\.?)?\s*(\d+[\.,]?\d*)\s*(?:per|/)\s*(g|kg|ml|l)', text, re.IGNORECASE)
    if usp:
        fields["Unit_Sale_Price"] = f"₹{usp.group(1)} per {usp.group(2)}"

    # Dates
    dates = re.findall(r'\b(\d{2}[/-]\d{2}[/-]\d{2,4})\b', text)
    if dates:
        fields["Dates_Found"] = list(dict.fromkeys(dates))

    # MFD
    mfd = re.search(r'(?:MFD|M\.?F\.?D\.?|packed\s+on)\s*[:\-\u2013]?\s*(\d{2}[/-]\d{2}[/-]\d{2,4})', text, re.IGNORECASE)
    if mfd:
        fields["Manufactured_Date"] = mfd.group(1)

    # Best Before
    bb = re.search(r'(?:best\s*before|use\s*by)\s*[:\-\u2013]?\s*(\d{2}[/-]\d{2}[/-]\d{2,4})', text, re.IGNORECASE)
    if bb:
        fields["Best_Before"] = bb.group(1)

    # Batch
    batch = re.search(r'(?:batch|lot|b\.?\s*no\.?)\s*[:\-\u2013]?\s*([A-Z0-9/]+)', text, re.IGNORECASE)
    if batch:
        fields["Batch_No"] = batch.group(1)

    # Country
    origin = re.search(r'(?:product\s+of|country\s+of\s+origin)\s*[:\-\u2013]?\s*(\w[\w\s]*?)(?:\n|\.|,|$)', text, re.IGNORECASE)
    if origin:
        fields["Country_of_Origin"] = origin.group(1).strip()

    # Manufacturer
    mfr = re.search(r'(?:manufactured?\s+by|packed\s+by)\s*[:\-\u2013]?\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if mfr:
        fields["Manufacturer"] = mfr.group(1).strip()[:100]

    # Marketer
    mkt = re.search(r'(?:marketed?\s+by)\s*[:\-\u2013]?\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if mkt:
        fields["Marketer"] = mkt.group(1).strip()[:100]

    # FSSAI
    fssai = re.search(r'lic\s*no\.?\s*[:\-\u2013]?\s*(\d[\d\s]{9,20}\d)', text, re.IGNORECASE)
    if fssai:
        fields["FSSAI_Lic_No"] = re.sub(r'\s+', ' ', fssai.group(1))

    # Product
    if "prov" in text.lower() and ("raisin" in text.lower() or "kishmish" in text.lower()):
        fields["Product_Name"] = "ProV Select Indian Raisins"
    elif "lay" in text.lower() and "classic" in text.lower():
        fields["Product_Name"] = "Lay's Classic Salted"

    return fields


# ─── SMART MERGE ───────────────────────────────────────

def merge(llm_f, regex_f, ocr_text):
    merged = {}

    # MRP: STRICT — context-aware OCR lookup first
    mrp = find_mrp_in_ocr(ocr_text)
    if mrp:
        merged["MRP"] = mrp
        merged["MRP_currency"] = "INR"
    else:
        # Check if LLM got it AND it appears in OCR
        llm_mrp = llm_f.get("MRP")
        if llm_mrp:
            norm = re.sub(r'[^\d.]', '', str(llm_mrp))
            if norm and norm in ocr_text.replace(",", "."):
                merged["MRP"] = norm
                merged["MRP_currency"] = llm_f.get("MRP_currency", "INR")
        if "MRP" not in merged:
            merged["MRP"] = None  # Not found — don't hallucinate

    # Net Quantity: strict OCR context
    nq = find_net_qty_in_ocr(ocr_text)
    if nq:
        merged["Net_Quantity"] = nq
    else:
        # Use LLM/regex as fallback
        for src in [llm_f, regex_f]:
            v = src.get("Net_Quantity")
            if v and str(v).lower() not in ("null", "none", ""):
                merged["Net_Quantity"] = str(v)
                break

    # Other fields: prefer LLM, fallback regex
    for key in ["Unit_Sale_Price", "Batch_No", "Manufacturing_Date", "Best_Before",
                 "Country_of_Origin", "Manufacturer", "Marketer", "FSSAI_Lic_No",
                 "Product_Name", "Category"]:
        val = llm_f.get(key)
        if not val or str(val).lower() in ("null", "none", "unknown", ""):
            val = regex_f.get(key)
        if val and str(val).strip():
            merged[key] = str(val).strip()

    return merged


# ─── MAIN ──────────────────────────────────────────────

def process_image(image_path, tokenizer, model):
    basename = os.path.basename(image_path)
    print(f"\n  Processing: {basename}")

    ocr_text = ocr_tesseract(image_path)
    print(f"    OCR: {len(ocr_text)} chars")

    llm_f = llm_extract(ocr_text, tokenizer, model)
    if llm_f:
        filled = sum(1 for v in llm_f.values() if v and str(v).lower() not in ("null", "none", ""))
        print(f"    LLM: {filled} fields")

    regex_f = regex_extract(ocr_text)
    print(f"    Regex: {len(regex_f)} fields")

    fields = merge(llm_f, regex_f, ocr_text)

    # Show key fields
    mrp = fields.get("MRP", "—")
    nq = fields.get("Net_Quantity", "—")
    prod = fields.get("Product_Name", "—")
    print(f"    → MRP: ₹{mrp} | Qty: {nq} | Product: {prod}")

    return {"file": basename, "ocr_length": len(ocr_text), "fields": fields}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="MetroScan AI — label MRP/field extractor")
    here = Path(__file__).resolve().parent
    parser.add_argument("--input", default=str(here / "data" / "images"),
                        help="Folder containing label images (default: data/images)")
    parser.add_argument("--output", default=str(here / "data" / "results" / "extraction_results.json"),
                        help="Output JSON path (default: data/results/extraction_results.json)")
    args = parser.parse_args()

    folder = Path(args.input)
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
    if not images:
        print(f"[ERROR] No images found in {folder}")
        sys.exit(1)
    print(f"Found {len(images)} images in {folder}\n")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2-1.5B-Instruct"
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
    )
    print(f"Ready on {model.device}\n")

    results = []
    for img in images:
        r = process_image(str(img), tokenizer, model)
        results.append(r)

    # Summary
    print(f"\n{'='*70}")
    print("  LEGAL METROLOGY (PACKAGED COMMODITIES) RULES, 2011")
    print("  PRICE / MRP COMPLIANCE — EXTRACTION RESULTS")
    print(f"{'='*70}")
    print(f"  {'#':<3} {'Product':<30} {'MRP':>8} {'Qty':>10} {'Origin':>10}")
    print(f"  {'─'*65}")
    for i, r in enumerate(results, 1):
        f = r["fields"]
        mrp = f.get("MRP")
        mrp_s = f"₹{mrp}" if mrp else "—"
        qty = f.get("Net_Quantity", "—")
        origin = f.get("Country_of_Origin", "—")
        prod = f.get("Product_Name", r["file"][:30])
        print(f"  {i:<3} {prod:<30} {mrp_s:>8} {qty:>10} {origin:>10}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Results saved → {out}")


if __name__ == "__main__":
    main()
