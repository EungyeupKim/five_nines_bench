"""The two inputs a run reads: the prompt corpus and its embedding matrix, row-aligned."""

import json
import os

import numpy as np
import orjson


DATASET_NAME = "wildchat_4m_inc_multi_no_dedup_8192_shuffled_notrunc"   # read from <data root>/dataset/
EMBEDDINGS_NAME = f"Qwen3-Embedding-8B_{DATASET_NAME}_baseline_pca1024_fp16.npy"   # <data root>/embeddings/


def _default_wild_data_root():
    """Root for the dataset, q_cache and stage2 defaults: $HF_HOME/wild."""
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "wild")


class LazyJsonlDataset:
    """List-like view over a .jsonl that parses ONE row per __getitem__ instead of
    materializing all of them."""

    __slots__ = ("path", "offsets", "instructions_only", "_cache", "_cache_max", "_fh")

    def __init__(self, path, offsets, instructions_only=False, cache_max=200_000):
        self.path = path
        self.offsets = offsets
        self.instructions_only = instructions_only
        self._cache = {}
        self._cache_max = cache_max
        self._fh = None

    def __len__(self):
        return len(self.offsets) - 1

    def _file(self):
        if self._fh is None:
            self._fh = open(self.path, "rb")
        return self._fh

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        n = len(self)
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"index {i} out of range for {n} records")
        hit = self._cache.get(i)
        if hit is not None:
            return hit
        f = self._file()
        f.seek(int(self.offsets[i]))
        raw = f.read(int(self.offsets[i + 1]) - int(self.offsets[i]))
        rec = orjson.loads(raw)
        if self.instructions_only:
            rec = rec["instruction"]
        if len(self._cache) < self._cache_max:
            self._cache[i] = rec
        return rec

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getstate__(self):
        return (self.path, self.offsets, self.instructions_only, self._cache_max)

    def __setstate__(self, st):
        self.path, self.offsets, self.instructions_only, self._cache_max = st
        self._cache, self._fh = {}, None


def _offsets_path(file_path):
    return file_path + ".offsets.npy"


def build_jsonl_offsets(file_path, force=False, verbose=True, block=1 << 26):
    """Byte offsets for every non-blank line, cached at <file>.offsets.npy."""
    import numpy as np
    out = _offsets_path(file_path)
    st = os.stat(file_path)
    if os.path.exists(out) and not force:
        try:
            off = np.load(out)
            if len(off) and int(off[-1]) == st.st_size:
                return off
            if verbose:
                print(f"[jsonl-index] stale ({int(off[-1]) if len(off) else 0} != "
                      f"{st.st_size} bytes); rebuilding")
        except Exception:
            if verbose:
                print(f"[jsonl-index] unreadable; rebuilding {out}")

    if verbose:
        print(f"[jsonl-index] scanning {file_path} ({st.st_size/1024**3:.1f} GB) ...",
              flush=True)
    ends = []
    base = 0
    with open(file_path, "rb") as f:
        while True:
            buf = f.read(block)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint8)
            nl = np.flatnonzero(a == 0x0A)
            if nl.size:
                ends.append(nl.astype(np.int64) + (base + 1))
            base += len(buf)
            if verbose and base % (block * 64) == 0:
                print(f"  [jsonl-index] {base/1024**3:.1f}/{st.st_size/1024**3:.1f} GB",
                      flush=True)
    ends = np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64)
    bounds = np.empty(len(ends) + 1, dtype=np.int64)
    bounds[0] = 0
    bounds[1:] = ends
    if bounds[-1] != st.st_size:
        bounds = np.append(bounds, np.int64(st.st_size))

    starts, lengths = bounds[:-1], np.diff(bounds)
    keep = lengths > 1
    short = np.flatnonzero(keep & (lengths <= 16))
    if short.size:
        with open(file_path, "rb") as f:
            for j in short:
                f.seek(int(starts[j]))
                if not f.read(int(lengths[j])).strip():
                    keep[j] = False
    off = np.append(starts[keep], np.int64(st.st_size))
    tmp = f"{out}.tmp{os.getpid()}.npy"
    np.save(tmp, off)
    os.replace(tmp, out)
    if verbose:
        print(f"[jsonl-index] {len(off)-1:,} records -> {out}")
    return off


def load_dataset_lazy(dataset_path, instructions_only: bool=False):
    """Open a processed .jsonl as a list-like view, parsing one record per index."""
    file_path = os.path.join(dataset_path, f"{DATASET_NAME}.jsonl")
    off = build_jsonl_offsets(file_path)
    return LazyJsonlDataset(file_path, off, instructions_only=instructions_only)


def build_stacked_dataset():
    """Open the prompt corpus as a lazy, list-like view, index-aligned with the embeddings."""
    ds_dir = os.path.join(_default_wild_data_root(), "dataset")
    full = load_dataset_lazy(ds_dir)
    print(f"Dataset: {len(full)} prompts ({DATASET_NAME})")
    return full


class EmbeddingStore:
    """Reads rows of the released embedding matrix from a read-only .npy memmap."""

    def __init__(self, mm, batch):
        self.mm = mm
        self.batch = batch

    def __len__(self):
        return self.mm.shape[0]

    def rows(self, indices):
        """Embeddings for `indices` (duplicates/unsorted OK), as float32."""
        return np.asarray(self.mm[np.asarray(indices, dtype=np.int64)], dtype=np.float32)

    def iter_chunks(self):
        """Yield (start, chunk) over the whole matrix, `batch` rows at a time, as float32."""
        for s in range(0, len(self), self.batch):
            yield s, np.asarray(self.mm[s:s + self.batch], dtype=np.float32)


def load_embedding_store(args, n_data):
    """Open the released embedding matrix and check it matches the dataset."""
    path = (getattr(args, "reduced_embeds_path", "")
            or os.path.join(_default_wild_data_root(), "embeddings", EMBEDDINGS_NAME))
    if not os.path.exists(path):
        raise SystemExit(f"embedding matrix not found: {path}\n"
                         f"Download it as in the README, or pass --reduced_embeds_path.")
    mm = np.load(path, mmap_mode="r")
    assert mm.ndim == 2, f"{path} has shape {mm.shape}; expected 2-D"
    if mm.shape[0] != n_data:
        raise SystemExit(f"--reduced_embeds_path has {mm.shape[0]:,} rows but the dataset "
                         f"has {n_data:,}. Wrong corpus, or the file predates a dataset "
                         f"change.")
    side = os.path.splitext(path)[0] + ".json"
    if os.path.exists(side):
        with open(side) as f:
            meta = json.load(f)
        src = meta.get("source_path", "")
        if os.path.exists(src):
            st = os.stat(src)
            if st.st_size != meta.get("source_size"):
                raise SystemExit(
                    f"--reduced_embeds_path is STALE: its source\n  {src}\nhas changed "
                    f"size since the projection was built, so the fit would run on a "
                    f"projection of a corpus that no longer exists.")
        print(f"Reduced embeddings: {mm.shape} {mm.dtype} <- {path}\n"
              f"  pca_dim={meta.get('pca_dim')} "
              f"explained_variance={100*float(meta.get('explained_variance_ratio', 0)):.2f}% "
              f"(pre-transformed)")
    else:
        print(f"Reduced embeddings: {mm.shape} {mm.dtype} <- {path}  (no .json sidecar -- "
              f"provenance unverified)")
    return EmbeddingStore(mm, args.embed_batch)
