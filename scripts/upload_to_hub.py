"""Back up results to a private Hugging Face model repo and verify the upload.

  # before training: check the token works and create the repo (fails fast on a bad token)
  python scripts/upload_to_hub.py --check

  # after training: upload files into final/ and compare their size (and SHA-256) with the local copies
  python scripts/upload_to_hub.py --prefix final/ checkpoints/base/averaged.pt data/wmt14_en_de/spm.model

Token: the HF_TOKEN environment variable, or a saved `hf auth login`. Repo: --repo, else HF_REPO,
else "<your HF username>/transformer-nmt-<config>". With no token the script prints why and exits 0,
so the pipeline still runs; pass --required to make that an error instead.
"""
import argparse
import os
import sys

from transformer_nmt.hub import ensure_repo, hub_status, resolve_repo, upload_and_verify

BAR = "=" * 78


def banner(*lines):
    print("\n" + BAR + "\n" + "\n".join(lines) + "\n" + BAR + "\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="local files to upload")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--config", default="base", help="used only for the default repo name")
    ap.add_argument("--prefix", default="", help="folder in the repo, e.g. final/")
    ap.add_argument("--check", action="store_true", help="only check the token and create the repo")
    ap.add_argument("--required", action="store_true", help="fail if no token is set")
    ap.add_argument("--skip-missing", action="store_true", help="skip listed files that don't exist")
    args = ap.parse_args()

    api, reason = hub_status()
    if api is None:
        msg = f"[hub] Upload to Hugging Face is OFF: {reason}."
        if args.required:
            sys.exit(msg)
        banner(msg, "[hub] Your results stay ONLY on this machine. Download them before you destroy it.")
        return

    try:
        repo = ensure_repo(api, resolve_repo(api, args.repo, args.config))
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[hub] ERROR: could not reach or create the Hugging Face repo: {e}\n"
                 "[hub] Is your token a WRITE token? Fix it, or unset HF_TOKEN to train without uploads.")
    url = f"https://huggingface.co/{repo}"

    if args.check:
        print(f"[hub] OK: token works, results will be uploaded to {url} (private)", flush=True)
        return

    files = []
    for f in args.files:
        if os.path.isfile(f):
            files.append(f)
        elif args.skip_missing:
            print(f"[hub] skipping missing file {f}")
        else:
            sys.exit(f"[hub] ERROR: file not found: {f}")
    if not files:
        sys.exit("[hub] ERROR: nothing to upload")

    total = sum(os.path.getsize(f) for f in files) / 2**20
    print(f"[hub] uploading {len(files)} files ({total:.0f} MB) to {url} ...", flush=True)
    try:
        uploaded, commit_url = upload_and_verify(
            api, repo, {f: os.path.basename(f) for f in files}, prefix=args.prefix,
            message=f"Upload {', '.join(os.path.basename(f) for f in files)}")
    except Exception as e:  # noqa: BLE001
        banner("[hub] UPLOAD FAILED. DO NOT DESTROY THIS INSTANCE: your model exists only here.",
               f"[hub] {type(e).__name__}: {e}",
               "[hub] Retry with:  python scripts/upload_to_hub.py --prefix " + (args.prefix or "''") + " "
               + " ".join(files))
        sys.exit(1)

    lines = [f"[hub] UPLOAD VERIFIED: every file below is on the Hub with the same size as here."]
    lines += [f"[hub]   {p:<40} {s / 2**20:9.1f} MB" for p, s in uploaded]
    lines += [f"[hub] Repo:   {url}/tree/main/{args.prefix}", f"[hub] Commit: {commit_url}",
              "[hub] Open the repo link in your browser to double-check before you destroy the instance."]
    banner(*lines)


if __name__ == "__main__":
    main()
