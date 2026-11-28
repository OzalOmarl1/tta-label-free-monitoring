"""
Script that Downloads the CIFAR-10-C Severity 5 Slices Concurrently with curl and Saves Them as .npy
"""

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

HF_BASE_URL = "https://huggingface.co/datasets/YashP54/cifar10-c/resolve/main"
START_BYTE = 122880128
END_BYTE = 153600127
EXPECTED_BYTES = 30720000


def download_corruption_slice(corruption: str, save_dir: str = "data/cifar10_c"):
    os.makedirs(save_dir, exist_ok=True)
    out_npy = os.path.join(save_dir, f"{corruption}_s5.npy")
    if os.path.exists(out_npy):
        try:
            arr = np.load(out_npy)
            if arr.shape == (10000, 32, 32, 3) and arr.dtype == np.uint8:
                print(f"[{corruption}] Already present and verified.")
                return out_npy
        except Exception:
            pass

    temp_raw = os.path.join(save_dir, f"{corruption}.raw")
    url = f"{HF_BASE_URL}/{corruption}.npy"
    print(f"[{corruption}] Downloading (30.72 MB)...")

    cmd = [
        "curl.exe", "-L", "-s",
        "-r", f"{START_BYTE}-{END_BYTE}",
        "-o", temp_raw,
        url,
    ]
    t0 = time.time()
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"curl error: {res.returncode}")

    actual_size = os.path.getsize(temp_raw)
    if actual_size != EXPECTED_BYTES:
        raise ValueError(f"Size mismatch: {actual_size} != {EXPECTED_BYTES}")

    with open(temp_raw, "rb") as f:
        raw_data = f.read()
    arr = np.frombuffer(raw_data, dtype=np.uint8).reshape(10000, 32, 32, 3)
    np.save(out_npy, arr)
    if os.path.exists(temp_raw):
        os.remove(temp_raw)
    print(f"[{corruption}] Saved successfully: {time.time()-t0:.1f} s -> {out_npy}")
    return out_npy


if __name__ == "__main__":
    t_start = time.time()
    print("Downloading CIFAR-10-C (Severity 5) corruptions concurrently (3 workers)...")
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(download_corruption_slice, c): c for c in CORRUPTIONS}
        for f in as_completed(futures):
            c = futures[f]
            try:
                f.result()
            except Exception as e:
                print(f"[{c}] Download error: {e}")
                raise

    print(f"\nAll corruptions done. Total time: {(time.time()-t_start)/60:.2f} minutes.")
