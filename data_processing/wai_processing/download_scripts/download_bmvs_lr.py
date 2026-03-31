# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified: only download BlendedMVS low-res, with proxy acceleration

import argparse
import subprocess
import zipfile
from concurrent.futures import as_completed, ThreadPoolExecutor
from pathlib import Path

import requests
from tqdm import tqdm


PROXY = "https://gh-proxy.com"  # 如果这个不通，换 https://ghproxy.net 或 https://mirror.ghproxy.com

BLENDEDMVS_LOWRES_CONFIG = {
    "base_url": f"{PROXY}/https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0",
    "prefix": "BlendedMVS",
    "num_files": 15,
    "combined_name": "BlendedMVS_combined.zip",
}


def get_urls():
    config = BLENDEDMVS_LOWRES_CONFIG
    urls = []
    for i in range(1, config["num_files"] + 1):
        filename = f"{config['prefix']}.z{i:02d}"
        urls.append(f"{config['base_url']}/{filename}")
    urls.append(f"{config['base_url']}/{config['prefix']}.zip")
    return urls


def download_file(url, save_dir):
    local_filename = Path(save_dir) / url.split("/")[-1]
    try:
        if local_filename.exists() and local_filename.stat().st_size > 0:
            print(f"Already exists, skipping: {local_filename.name}")
            return local_filename

        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total_size = int(r.headers.get("content-length", 0))
            with (
                open(local_filename, "wb") as f,
                tqdm(
                    total=total_size,
                    unit="iB",
                    unit_scale=True,
                    desc=local_filename.name,
                    leave=False,
                ) as pbar,
            ):
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
                    pbar.update(len(chunk))
        return local_filename
    except requests.exceptions.RequestException as e:
        print(f"\nError downloading {url}: {e}")
        return None


def combine_zip(zip_dir):
    config = BLENDEDMVS_LOWRES_CONFIG
    print(f"\nCombining split archives...")
    main_zip_part = zip_dir / f"{config['prefix']}.zip"
    combined_zip_output = zip_dir / config["combined_name"]

    if combined_zip_output.exists() and combined_zip_output.stat().st_size > 0:
        print(f"Combined file already exists, skipping.")
        return combined_zip_output

    command = ["zip", "-s-", str(main_zip_part.name), "-O", str(combined_zip_output.name)]
    try:
        subprocess.run(command, cwd=zip_dir, check=True, capture_output=True, text=True)
        print(f"Successfully combined: {combined_zip_output}")
        return combined_zip_output
    except Exception as e:
        print(f"Error combining: {e}")
        return None


def unzip_file(zip_path, extract_dir):
    if not zip_path or not zip_path.exists():
        return f"Skipping: {zip_path} not found."
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            file_list = zip_ref.infolist()
            if file_list and (extract_dir / file_list[0].filename).exists():
                return f"Already extracted, skipping {zip_path.name}."
            for file in tqdm(file_list, desc=f"Unzipping {zip_path.name}", leave=False):
                zip_ref.extract(file, extract_dir)
        return f"Done: {zip_path.name}"
    except Exception as e:
        return f"Error unzipping {zip_path.name}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Download BlendedMVS low-res only.")
    parser.add_argument("--target_dir", type=str, default="/xs-train-nas/jxs/LC/data4map")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--proxy", type=str, default=None,
                        help="Override proxy, e.g. https://ghproxy.net")
    args = parser.parse_args()

    if args.proxy:
        BLENDEDMVS_LOWRES_CONFIG["base_url"] = (
            f"{args.proxy}/https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0"
        )

    target_dir = Path(args.target_dir)
    zip_dir = target_dir / "blendedmvs_zip"
    extract_dir = target_dir / "blendedmvs"
    zip_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"Proxy: {BLENDEDMVS_LOWRES_CONFIG['base_url'].split('/https')[0]}")
    print(f"Zip dir:     {zip_dir}")
    print(f"Extract dir: {extract_dir}\n")

    # 1. Download
    print("--- Downloading BlendedMVS low-res (15 parts + 1 zip descriptor) ---")
    urls = get_urls()
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(download_file, url, zip_dir): url for url in urls}
        for future in tqdm(as_completed(futures), total=len(urls), desc="Overall Progress"):
            future.result()
    print("Download complete.\n")

    # 2. Combine
    print("--- Combining split archives ---")
    combined = combine_zip(zip_dir)

    # 3. Unzip
    if combined:
        print("\n--- Unzipping ---")
        print(unzip_file(combined, extract_dir))

    print("\nAll done!")


if __name__ == "__main__":
    main()