"""Open Qwen4 checkpoint shards locally or stage one Hub shard at a time."""

from contextlib import contextmanager
import fcntl
import json
import os
import re
import shutil
import struct
from pathlib import Path
import tempfile

from safetensors import safe_open

import qv_format


class HubCheckpoint:
    def __init__(self, repo, revision, staging):
        from huggingface_hub import HfApi, hf_hub_download

        self.repo = repo
        self.revision = HfApi().model_info(repo, revision=revision).sha
        self.staging = staging
        self._download = hf_hub_download
        self._current = None
        self._headers = {}
        print(f"Qwen4 source {self.repo}@{self.revision}", flush=True)

        for name in ("config.json", "model.safetensors.index.json", "generation_config.json"):
            self.download(name)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            incoming = self.download("tokenizer-compat/" + name)
            target = staging / name
            if not target.exists() or not incoming.samefile(target):
                shutil.copyfile(incoming, target)

    def download(self, name):
        return Path(self._download(self.repo, filename=name, revision=self.revision, local_dir=self.staging))

    def _read_range(self, shard, first, last):
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers, get_session

        url = hf_hub_url(self.repo, filename=shard, revision=self.revision)
        headers = build_hf_headers()
        headers["Range"] = f"bytes={first}-{last}"
        with get_session().stream("GET", url, headers=headers, follow_redirects=True, timeout=30) as response:
            span = response.headers.get("Content-Range", "")
            if response.status_code != 206 or not re.fullmatch(rf"bytes {first}-{last}/\d+", span):
                raise OSError(f"{shard}: expected HTTP 206 for bytes {first}-{last}, got {response.status_code}")
            result = response.read()
        if len(result) != last - first + 1:
            raise OSError(f"{shard}: truncated HTTP range")
        return result

    def read_int64(self, name, shard):
        if shard not in self._headers:
            size, = struct.unpack("<Q", self._read_range(shard, 0, 7))
            if not 0 < size <= 8 << 20:
                raise ValueError(f"{shard}: invalid safetensors header size")
            self._headers[shard] = size + 8, json.loads(self._read_range(shard, 8, size + 7))
        base, header = self._headers[shard]
        tensor = header[name]
        start, end = tensor["data_offsets"]
        shape = tensor["shape"]
        if (tensor["dtype"] != "I64" or len(shape) != 1 or not 0 < shape[0] <= 1024
                or start < 0 or end - start != shape[0] * 8):
            raise ValueError(f"{name}: expected a small int64 vector")
        return list(struct.unpack(f"<{shape[0]}q", self._read_range(shard, base + start, base + end - 1)))

    def open_shard(self, name):
        if self._current is not None and self._current.name != name:
            self._current.unlink()
            self._current = None
        if self._current is None:
            self._current = self.download(name)
        return safe_open(self._current, framework="pt")


def open_local_shard(checkpoint, name):
    return safe_open(checkpoint / name, framework="pt")


@contextmanager
def stage_checkpoint(output, repo, revision, stage_dir=None):
    if stage_dir is not None:
        stage_dir.mkdir(parents=True, exist_ok=True)
        yield stage_dir, HubCheckpoint(repo, revision, stage_dir)
    else:
        with tempfile.TemporaryDirectory(prefix=".qwen4-source-", dir=output.parent) as temp:
            staging = Path(temp)
            yield staging, HubCheckpoint(repo, revision, staging)


class ConversionOutput:
    """Commit a converted shard before fetching the next one.

    A retry truncates the container to the last committed shard boundary.
    The final filename only appears after publishing the complete header.
    """

    def __init__(self, path, identity):
        self.path = path
        self.identity = identity
        self.partial = path.with_suffix(path.suffix + ".partial")
        self.journal = path.with_suffix(path.suffix + ".progress.json")

    def __enter__(self):
        self.lock = self.path.with_suffix(self.path.suffix + ".conversion.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX)
            return self.open()
        except BaseException:
            self.lock.close()
            raise

    def open(self):
        resume = None
        self.state = {}
        if self.journal.is_file():
            index = json.loads(self.journal.read_text())
            if index["identity"] != self.identity:
                raise ValueError(f"{self.journal}: saved conversion has different source or quantization")
            offset = index["offset"]
            if not self.partial.exists() and self.path.is_file():
                # Publish may have completed just before the progress file was removed.
                self.journal.unlink()
            else:
                if self.partial.stat().st_size < qv_format.ContainerWriter.HDR + offset:
                    raise ValueError(f"{self.partial}: shorter than saved conversion progress")
                resume = offset, index["tensors"]
                self.state = index["state"]
        self.writer = qv_format.ContainerWriter(self.partial, resume=resume)
        return self

    def commit(self, state):
        self.writer.f.flush()
        os.fsync(self.writer.f.fileno())
        pending = self.journal.with_suffix(".json.tmp")
        with pending.open("w") as file:
            json.dump(dict(identity=self.identity, state=state, offset=self.writer.off,
                           tensors=self.writer.tensors), file)
            file.flush()
            os.fsync(file.fileno())
        pending.replace(self.journal)
        self.state = state

    def publish(self, config, blobs=None, meta=None):
        self.writer.close(config, blobs=blobs, meta=meta)
        self.partial.replace(self.path)
        self.journal.unlink(missing_ok=True)

    def __exit__(self, *exc):
        self.writer.f.close()
        self.lock.close()
