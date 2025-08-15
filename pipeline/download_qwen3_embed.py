#!/usr/bin/env python3
import os, sys, time, argparse, traceback
from pathlib import Path
from typing import List, Optional
from huggingface_hub import snapshot_download, logging as hf_logging

def sizeof_fmt(num: int) -> str:
    for unit in ["B","KB","MB","GB","TB"]:
        if num < 1024.0: return f"{num:3.1f}{unit}"
        num /= 1024.0
    return f"{num:.1f}PB"

def list_files(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.is_file()]

def main():
    ap = argparse.ArgumentParser(description="Hugging Face model snapshot downloader (resumable).")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B", help="repo id")
    ap.add_argument("--revision", default=None, help="branch/tag/commit (optional)")
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"),
                    help="HF cache dir")
    ap.add_argument("--local-dir", default=None,
                    help="Optional: also copy snapshot into a plain folder (no symlinks).")
    ap.add_argument("--include", default=None,
                    help="Comma-separated allow patterns, e.g. '.*\\.safetensors,config\\.json'")
    ap.add_argument("--exclude", default=None,
                    help="Comma-separated ignore patterns")
    ap.add_argument("--retries", type=int, default=5, help="retry count on network errors")
    ap.add_argument("--workers", type=int, default=16, help="max parallel workers")
    args = ap.parse_args()

    # Pretty logs
    hf_logging.set_verbosity_info()

    allow_patterns = None
    ignore_patterns = None
    if args.include:
        allow_patterns = [s.strip() for s in args.include.split(",") if s.strip()]
    if args.exclude:
        ignore_patterns = [s.strip() for s in args.exclude.split(",") if s.strip()]

    cache_dir = os.path.expanduser(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # Speed tip (optional): enable rust downloader if installed
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    last_exc = None
    for attempt in range(1, args.retries + 1):
        try:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                  f"Downloading {args.model} (rev={args.revision}) → cache={cache_dir}  "
                  f"(attempt {attempt}/{args.retries})")
            snapshot_path = snapshot_download(
                repo_id=args.model,
                revision=args.revision,
                cache_dir=cache_dir,
                resume_download=True,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                max_workers=args.workers,
                local_dir=args.local_dir,             # if provided, writes a full copy
                local_dir_use_symlinks=False          # plain files (safe for zipping/moving)
            )
            root = Path(snapshot_path)
            files = list_files(root)
            total = sum(p.stat().st_size for p in files)
            print(f"✅ Done: {args.model}")
            print(f"   Snapshot: {root}")
            print(f"   Files   : {len(files)}")
            print(f"   Size    : {sizeof_fmt(total)}")
            return 0
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            return 130
        except Exception as e:
            last_exc = e
            print(f"⚠️  Error on attempt {attempt}: {e}")
            traceback.print_exc()
            if attempt < args.retries:
                time.sleep(min(60, 5 * attempt))
            else:
                break

    print("❌ Failed to download after retries.")
    if last_exc:
        print(f"Last error: {last_exc}")
    return 1

if __name__ == "__main__":
    sys.exit(main())

# tmux new -s qwen_dl
# python download_qwen3_embed.py --model Qwen/Qwen3-Embedding-8B --workers 32
# # 백그라운드로
# Ctrl+b, d
# # 재접속
# tmux attach -t qwen_dl
