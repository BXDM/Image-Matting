import os
import time
import json
import hashlib
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# ─── Configuration ────────────────────────────────────────────────────────────
WATCH_FOLDER = "./watch"          # folder to monitor (input & output)
MODEL_PATH   = "./BiRefNet"        # local BiRefNet model path
HASHES_FILE  = "./processed_hashes.json"
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STABILITY_INTERVAL = 0.5          # seconds between size checks
STABILITY_RETRIES  = 4            # how many consecutive stable checks required
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── Hash helpers ─────────────────────────────────────────────────────────────

def md5_of_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hashes(path: str) -> set:
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        return set(data)
    return set()


def save_hashes(path: str, hashes: set):
    with open(path, "w") as f:
        json.dump(list(hashes), f, indent=2)


# ─── File stability check ──────────────────────────────────────────────────────

def wait_until_stable(filepath: str) -> bool:
    """Return True when the file size stops changing; False if file disappears."""
    prev_size = -1
    stable_count = 0
    while stable_count < STABILITY_RETRIES:
        try:
            size = os.path.getsize(filepath)
        except OSError:
            return False
        if size == prev_size and size > 0:
            stable_count += 1
        else:
            stable_count = 0
        prev_size = size
        time.sleep(STABILITY_INTERVAL)
    return True


# ─── Model loading ────────────────────────────────────────────────────────────

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Loading BiRefNet from {MODEL_PATH} on {device.upper()} ...")
    model = AutoModelForImageSegmentation.from_pretrained(
        MODEL_PATH, trust_remote_code=True
    )
    model.to(device)
    # Use float32 so input (float) matches model weights; avoids "Input type (float) and bias type (Half)" on CPU
    model = model.float()
    model.eval()
    log.info("Model loaded.")
    return model, device


# ─── Inference ────────────────────────────────────────────────────────────────

# BiRefNet was trained at 1024×1024; we resize only for inference then restore.
_INFER_SIZE = 1024

_transform = transforms.Compose([
    transforms.Resize((_INFER_SIZE, _INFER_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def remove_background(model, device, image_path: str) -> Image.Image:
    orig = Image.open(image_path).convert("RGB")
    orig_w, orig_h = orig.size

    inp = _transform(orig).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(inp)

    # BiRefNet returns a list of predictions; use the last (finest) one.
    mask_tensor = preds[-1].squeeze()          # (H, W) or (1, H, W)
    if mask_tensor.dim() == 3:
        mask_tensor = mask_tensor.squeeze(0)

    mask_tensor = torch.sigmoid(mask_tensor)
    mask_np = mask_tensor.cpu().numpy()        # values in [0, 1]

    # Resize mask back to original resolution
    mask_img = Image.fromarray((mask_np * 255).astype(np.uint8), mode="L")
    mask_img = mask_img.resize((orig_w, orig_h), Image.LANCZOS)

    # Compose RGBA output
    result = orig.copy().convert("RGBA")
    result.putalpha(mask_img)
    return result


# ─── Processing pipeline ──────────────────────────────────────────────────────

def is_nobg_file(path: str) -> bool:
    return Path(path).stem.endswith("_nobg")


def output_path_for(input_path: str) -> str:
    p = Path(input_path)
    return str(p.parent / (p.stem + "_nobg.png"))


def process_file(filepath: str, model, device, hashes: set):
    filepath = os.path.abspath(filepath)

    # Skip _nobg outputs
    if is_nobg_file(filepath):
        return

    ext = Path(filepath).suffix.lower()
    if ext not in SUPPORTED_EXT:
        return

    # Wait for the file to finish writing
    if not wait_until_stable(filepath):
        log.warning(f"File disappeared before processing: {filepath}")
        return

    # Hash-based dedup
    try:
        file_hash = md5_of_file(filepath)
    except OSError:
        log.warning(f"Cannot read file: {filepath}")
        return

    if file_hash in hashes:
        log.info(f"Skipping (already processed): {os.path.basename(filepath)}")
        return

    out_path = output_path_for(filepath)
    log.info(f"Processing: {os.path.basename(filepath)} ...")
    t0 = time.time()

    try:
        result = remove_background(model, device, filepath)
        result.save(out_path, "PNG")
    except Exception as e:
        log.error(f"Failed to process {filepath}: {e}")
        return

    elapsed = time.time() - t0
    log.info(f"Saved: {os.path.basename(out_path)}  ({elapsed:.2f}s)")

    # Record source hash so same file re-added later is skipped; then delete original, keep only result
    hashes.add(file_hash)
    try:
        save_hashes(HASHES_FILE, hashes)
        if os.path.isfile(filepath):
            os.remove(filepath)
            log.info(f"Removed original: {os.path.basename(filepath)}")
    except OSError as e:
        log.warning(f"Could not save hashes or remove original: {e}")


# ─── Watchdog handler ─────────────────────────────────────────────────────────

class ImageHandler(FileSystemEventHandler):
    def __init__(self, model, device, hashes):
        super().__init__()
        self.model  = model
        self.device = device
        self.hashes = hashes

    def on_created(self, event):
        if not event.is_directory:
            process_file(event.src_path, self.model, self.device, self.hashes)

    def on_moved(self, event):
        # Handles cases where editors write to a temp file then rename it
        if not event.is_directory:
            process_file(event.dest_path, self.model, self.device, self.hashes)


# ─── Startup scan ─────────────────────────────────────────────────────────────

def scan_existing(folder: str, model, device, hashes: set):
    """Right after model loads: process any source images not yet in hashes, then delete originals."""
    log.info("Scanning for unprocessed images ...")
    for fpath in sorted(Path(folder).iterdir()):
        if fpath.is_file():
            process_file(str(fpath), model, device, hashes)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(WATCH_FOLDER, exist_ok=True)

    hashes = load_hashes(HASHES_FILE)
    log.info(f"Loaded {len(hashes)} known hashes from {HASHES_FILE}")

    model, device = load_model()

    # First thing after model load: process any existing images not in hashes, then delete originals
    scan_existing(WATCH_FOLDER, model, device, hashes)

    handler  = ImageHandler(model, device, hashes)
    observer = Observer()
    observer.schedule(handler, path=WATCH_FOLDER, recursive=False)
    observer.start()
    log.info(f"Watching folder: {os.path.abspath(WATCH_FOLDER)}")
    log.info("Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Stopping watcher ...")
        observer.stop()
    observer.join()
    log.info("Done.")


if __name__ == "__main__":
    main()
