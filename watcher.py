import os
import time
import json
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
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
MAX_WORKERS = 4                   # concurrent processing threads
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── Hash state (only for files present in dir; when _nobg deleted, remove hash) ─

def md5_of_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state(path: str, watch_folder: str):
    """Load hashes and output_to_hash; sync: drop entries whose output file no longer exists."""
    hashes = set()
    output_to_hash = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                hashes = set(data.get("hashes", []))
                output_to_hash = dict(data.get("output_to_hash", {}))
            else:
                hashes = set(data) if isinstance(data, list) else set()
                output_to_hash = {}
        except (json.JSONDecodeError, TypeError):
            pass
    # Sync: remove hashes for which the _nobg file no longer exists
    folder = Path(watch_folder)
    synced = False
    for stem in list(output_to_hash):
        if not (folder / f"{stem}.png").exists():
            h = output_to_hash.pop(stem)
            hashes.discard(h)
            synced = True
    if synced:
        try:
            save_state(path, hashes, output_to_hash)
        except OSError:
            pass
    return hashes, output_to_hash


def save_state(path: str, hashes: set, output_to_hash: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"hashes": list(hashes), "output_to_hash": output_to_hash}, f, indent=2, ensure_ascii=False)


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


def process_file(filepath: str, model, device, hashes: set, output_to_hash: dict, state_lock: threading.Lock):
    filepath = os.path.abspath(filepath)

    if is_nobg_file(filepath):
        return

    ext = Path(filepath).suffix.lower()
    if ext not in SUPPORTED_EXT:
        return

    if not wait_until_stable(filepath):
        log.warning(f"File disappeared before processing: {filepath}")
        return

    try:
        file_hash = md5_of_file(filepath)
    except OSError:
        log.warning(f"Cannot read file: {filepath}")
        return

    with state_lock:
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

    output_stem = Path(out_path).stem  # e.g. "a_nobg"
    with state_lock:
        hashes.add(file_hash)
        output_to_hash[output_stem] = file_hash
        try:
            save_state(HASHES_FILE, hashes, output_to_hash)
        except OSError as e:
            log.warning(f"Could not save state: {e}")
    try:
        if os.path.isfile(filepath):
            os.remove(filepath)
            log.info(f"Removed original: {os.path.basename(filepath)}")
    except OSError as e:
        log.warning(f"Could not remove original: {e}")


# ─── Watchdog handler ─────────────────────────────────────────────────────────

class ImageHandler(FileSystemEventHandler):
    def __init__(self, model, device, hashes, output_to_hash, state_lock, executor):
        super().__init__()
        self.model = model
        self.device = device
        self.hashes = hashes
        self.output_to_hash = output_to_hash
        self.state_lock = state_lock
        self.executor = executor

    def _submit(self, filepath: str):
        self.executor.submit(
            process_file,
            filepath, self.model, self.device,
            self.hashes, self.output_to_hash, self.state_lock,
        )

    def on_created(self, event):
        if not event.is_directory:
            self._submit(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._submit(event.dest_path)

    def on_deleted(self, event):
        """When a _nobg output is deleted, remove its source hash so the same image can be processed again."""
        if event.is_directory:
            return
        p = Path(event.src_path)
        if p.suffix.lower() != ".png" or not p.stem.endswith("_nobg"):
            return
        stem = p.stem  # e.g. "a_nobg"
        with self.state_lock:
            if stem in self.output_to_hash:
                h = self.output_to_hash.pop(stem)
                self.hashes.discard(h)
                try:
                    save_state(HASHES_FILE, self.hashes, self.output_to_hash)
                    log.info(f"Output removed, cleared hash for: {p.name}")
                except OSError as e:
                    log.warning(f"Could not save state: {e}")


# ─── Startup scan ─────────────────────────────────────────────────────────────

def scan_existing(folder: str, model, device, hashes, output_to_hash, state_lock, executor):
    """Right after model loads: submit all source images to thread pool for processing."""
    log.info("Scanning for unprocessed images ...")
    for fpath in sorted(Path(folder).iterdir()):
        if fpath.is_file():
            executor.submit(
                process_file,
                str(fpath), model, device,
                hashes, output_to_hash, state_lock,
            )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(WATCH_FOLDER, exist_ok=True)

    hashes, output_to_hash = load_state(HASHES_FILE, WATCH_FOLDER)
    log.info(f"Loaded {len(hashes)} hashes from {HASHES_FILE} (synced with existing files)")

    model, device = load_model()
    state_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

    # First thing after model load: submit existing images for concurrent processing
    scan_existing(WATCH_FOLDER, model, device, hashes, output_to_hash, state_lock, executor)

    handler = ImageHandler(model, device, hashes, output_to_hash, state_lock, executor)
    observer = Observer()
    observer.schedule(handler, path=WATCH_FOLDER, recursive=False)
    observer.start()
    log.info(f"Watching folder: {os.path.abspath(WATCH_FOLDER)} (max_workers={MAX_WORKERS})")
    log.info("Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Stopping watcher ...")
        observer.stop()
    observer.join()
    executor.shutdown(wait=True)
    log.info("Done.")


if __name__ == "__main__":
    main()
