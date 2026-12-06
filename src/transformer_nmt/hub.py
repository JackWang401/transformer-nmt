"""Back up files to a private Hugging Face model repo, and check that they arrived intact.

Optional: everything here is a no-op unless `huggingface_hub` is installed and a token is found
(the HF_TOKEN environment variable, or a saved `hf auth login`).

The repo name comes from --hub-repo / the HF_REPO environment variable. If neither is set it
defaults to "<your HF username>/transformer-nmt-<config>". The repo is created private on first use.
"""
import hashlib
import os
import shutil
import threading


class HubError(RuntimeError):
    pass


def _api():
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        return None, "huggingface_hub is not installed (pip install huggingface_hub)"
    if not get_token():
        return None, "no Hugging Face token (set HF_TOKEN or run `hf auth login`)"
    return HfApi(), None


def hub_status():
    """(api, None) when uploads are possible, else (None, reason)."""
    return _api()


def resolve_repo(api, repo=None, config="base"):
    repo = repo or os.environ.get("HF_REPO")
    if not repo:
        repo = f"{api.whoami()['name']}/transformer-nmt-{config}"
    elif "/" not in repo:
        repo = f"{api.whoami()['name']}/{repo}"
    return repo


def ensure_repo(api, repo):
    """Create the private repo if needed. Fails early on a bad or read-only token."""
    api.create_repo(repo, private=True, exist_ok=True)
    return repo


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def upload_and_verify(api, repo, files, prefix="", message="upload"):
    """Upload {local_path: path_in_repo} in one commit, then check every remote file's size
    (and SHA-256 for large files). Raises HubError if anything is missing or different."""
    from huggingface_hub import CommitOperationAdd

    ops = []
    for local, remote in files.items():
        if not os.path.isfile(local):
            raise HubError(f"local file not found: {local}")
        ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{remote}", path_or_fileobj=local))
    commit = api.create_commit(repo, ops, commit_message=message)

    remote_paths = [op.path_in_repo for op in ops]
    info = {f.path: f for f in api.get_paths_info(repo, remote_paths, revision=commit.oid)}
    problems = []
    for local, op in zip(files, ops):
        rf = info.get(op.path_in_repo)
        size = os.path.getsize(local)
        if rf is None:
            problems.append(f"{op.path_in_repo}: missing on the Hub")
        elif rf.size != size:
            problems.append(f"{op.path_in_repo}: size {rf.size} on the Hub, {size} locally")
        elif getattr(rf, "lfs", None) is not None and rf.lfs.sha256 != _sha256(local):
            problems.append(f"{op.path_in_repo}: SHA-256 differs from the local file")
    if problems:
        raise HubError("upload check failed:\n  " + "\n  ".join(problems))
    return [(p, info[p].size) for p in remote_paths], commit.commit_url


def download_file(api, repo, path_in_repo, dest):
    """Download one file from the repo to dest. Returns dest, or None if the repo has no such file."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        cached = hf_hub_download(repo, path_in_repo, token=None)
    except EntryNotFoundError:
        return None
    shutil.copyfile(cached, dest + ".tmp")
    os.replace(dest + ".tmp", dest)
    return dest


class BackgroundUploader:
    """Uploads the newest checkpoint from the training loop without pausing training.
    If the previous upload is still running, the new request is skipped (the next one catches up).
    Errors are printed, never raised: a failed backup must not kill an 8-hour run."""

    def __init__(self, api, repo):
        self.api, self.repo = api, repo
        self._thread = None

    def submit(self, files, message):
        """files: {local_path: path_in_repo}."""
        if self._thread is not None and self._thread.is_alive():
            print("[hub] previous upload still running, skipping this one", flush=True)
            return
        # Snapshot first, so checkpoint pruning or a growing log can't change a file mid-upload:
        # hard-link big files (checkpoints are never modified after saving), copy small ones.
        snaps = {}
        for local, remote in files.items():
            snap = local + ".uploading"
            if os.path.exists(snap):
                os.remove(snap)
            try:
                if os.path.getsize(local) > 50 * 2**20:
                    os.link(local, snap)
                else:
                    shutil.copyfile(local, snap)
            except OSError:
                shutil.copyfile(local, snap)
            snaps[snap] = remote
        self._thread = threading.Thread(target=self._run, args=(snaps, message), daemon=True)
        self._thread.start()

    def _run(self, snaps, message):
        try:
            uploaded, _ = upload_and_verify(self.api, self.repo, snaps, message=message)
            mb = sum(s for _, s in uploaded) / 2**20
            print(f"[hub] backed up {', '.join(p for p, _ in uploaded)} to {self.repo} ({mb:.0f} MB, verified)",
                  flush=True)
        except Exception as e:  # noqa: BLE001 - report and keep training
            print(f"[hub] WARNING: checkpoint backup failed ({type(e).__name__}: {e}). Training continues.",
                  flush=True)
        finally:
            for snap in snaps:
                if os.path.exists(snap):
                    os.remove(snap)

    def wait(self):
        if self._thread is not None and self._thread.is_alive():
            print("[hub] waiting for the last checkpoint upload to finish...", flush=True)
            self._thread.join()
