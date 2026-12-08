"""Download a Kaggle kernel's output files one by one, streamed to disk, with retries.

Usage: python fetch_outputs.py <owner/kernel> <dest_dir> [exclude_regex]
Files whose name matches exclude_regex (default: the big cached image arrays) are skipped.
"""
import os, re, sys, time

import requests
import kaggle
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest


def fetch(kernel, dest, exclude=r"^(X|seg_X|seg_M)\.npy$", retries=5):
    owner, slug = kernel.split("/")
    os.makedirs(dest, exist_ok=True)
    for attempt in range(retries):
        try:
            with kaggle.api.build_kaggle_client() as kc:
                req = ApiListKernelSessionOutputRequest()
                req.user_name, req.kernel_slug = owner, slug
                resp = kc.kernels.kernels_api_client.list_kernel_session_output(req)
            break
        except Exception as e:
            print(f"listing failed ({e!r}); retry {attempt + 1}", flush=True)
            time.sleep(15)
    else:
        raise SystemExit(f"could not list outputs of {kernel}")
    got = []
    for item in resp.files:
        if exclude and re.search(exclude, os.path.basename(item.file_name)):
            print(f"skipping {item.file_name}", flush=True)
            continue
        out = os.path.join(dest, item.file_name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for attempt in range(retries):
            try:
                with requests.get(item.url, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    tmp = out + ".part"
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                os.replace(tmp, out)
                got.append(item.file_name)
                break
            except Exception as e:
                print(f"{item.file_name}: {e!r}; retry {attempt + 1}", flush=True)
                time.sleep(15)
        else:
            raise SystemExit(f"could not download {item.file_name}")
    if resp.log:
        open(os.path.join(dest, slug + ".log"), "w", encoding="utf-8").write(resp.log)
    print(f"downloaded {len(got)} files from {kernel} to {dest}", flush=True)
    return got


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or []))
