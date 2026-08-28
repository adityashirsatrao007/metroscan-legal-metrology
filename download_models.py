"""One-shot downloader for all Hugging Face models used by MetroScan AI.

Run:  python download_models.py
Requires internet + `pip install -U "huggingface_hub[cli]"` (or just huggingface_hub).
Models are cached in ~/.cache/huggingface/hub and auto-loaded by extract_price.py.
"""

from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen2-1.5B-Instruct",            # structured field extraction (always)
    "Qwen/Qwen2-VL-2B-Instruct",           # direct image->text OCR (GPU >= 6 GB)
    "microsoft/trocr-base-printed",        # printed-text OCR (optional swap)
    "naver-clova-ix/donut-base-finetuned-cord-v2",  # document OCR (optional)
]

if __name__ == "__main__":
    for m in MODELS:
        print(f"[download] {m} ...")
        snapshot_download(m, repo_type="model")
    print("[done] All models downloaded to ~/.cache/huggingface/hub")
