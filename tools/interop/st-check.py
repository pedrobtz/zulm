"""Files zulm writes, read by the reference readers (design §11).

    python tools/interop/st-check.py <dir>

safetensors through the `safetensors` package; the trainer-state file of
zl_trainer_save() through upstream's `gguf` package. A zulm tensor of R dim
c(d1, ..., dk) is stored as shape (dk, ..., d1), the same bytes.
"""
import json
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from safetensors import safe_open
from safetensors.numpy import load_file

SHAPES = {"v": (7,), "m": (3, 4), "t": (2, 3, 4)}


def expected(r_dim):
    n = int(np.prod(r_dim))
    x = np.arange(n, dtype=np.float64) / 8 - 3
    return x.reshape(tuple(reversed(r_dim))).astype(np.float32)


def check_safetensors(dir_):
    for name, dtype in (("f32", np.float32), ("f16", np.float16)):
        path = f"{dir_}/zulm-{name}.safetensors"
        got = load_file(path)
        assert sorted(got) == sorted(SHAPES), (name, sorted(got))
        for tname, r_dim in SHAPES.items():
            t = got[tname]
            assert t.dtype == dtype, (name, tname, t.dtype)
            assert np.array_equal(t.astype(np.float32), expected(r_dim)), (name, tname)
        with safe_open(path, framework="numpy") as f:
            assert f.metadata() == {"source": "zulm"}, f.metadata()
        print(f"ok  zulm-{name}.safetensors: {len(SHAPES)} tensors and metadata as written")
    # NumPy has no bfloat16, so the package lists the tensors and their
    # metadata, and the values are read through the header's offsets.
    path = f"{dir_}/zulm-bf16.safetensors"
    with safe_open(path, framework="numpy") as f:
        assert sorted(f.keys()) == sorted(SHAPES), sorted(f.keys())
        assert f.metadata() == {"source": "zulm"}, f.metadata()
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        data = fh.read()
    for tname, r_dim in SHAPES.items():
        h = header[tname]
        assert h["dtype"] == "BF16", (tname, h["dtype"])
        assert h["shape"] == list(reversed(r_dim)), (tname, h["shape"])
        a, b = h["data_offsets"]
        bits = np.frombuffer(data[a:b], dtype="<u2").astype(np.uint32) << 16
        have = bits.view(np.float32).reshape(tuple(reversed(r_dim)))
        assert np.array_equal(have, expected(r_dim)), tname
    print(f"ok  zulm-bf16.safetensors: {len(SHAPES)} tensors and metadata as written")


def field(r, key):
    f = r.fields[key]
    v = f.parts[f.data[0]]
    return bytes(v).decode() if f.types[0].name == "STRING" else v[0]


def check_trainer(dir_):
    r = GGUFReader(f"{dir_}/zulm-trainer.gguf")
    got = {t.name: t for t in r.tensors}
    names = ["w", "b", "zulm.opt.m.w", "zulm.opt.v.w", "zulm.opt.m.b", "zulm.opt.v.b"]
    assert sorted(got) == sorted(names), sorted(got)
    want = np.fromfile(f"{dir_}/zulm-trainer.f64", dtype="<f8").astype(np.float32)
    have = []
    for n in names:
        t = got[n]
        assert t.tensor_type == GGMLQuantizationType.F32, (n, t.tensor_type)
        have.append(np.asarray(t.data, dtype=np.float32).reshape(-1))
    assert np.array_equal(np.concatenate(have), want), "values differ from zulm's"
    assert field(r, "zulm.opt.type") == "adamw"
    assert int(field(r, "zulm.opt.version")) == 1
    assert int(field(r, "zulm.opt.steps")) == 3
    assert int(field(r, "zulm.opt.accumulate")) == 1
    assert np.float32(field(r, "zulm.opt.lr")) == np.float32(0.01)
    print("ok  zulm-trainer.gguf: parameters, moments and settings as zulm reports them")


if __name__ == "__main__":
    check_safetensors(sys.argv[1])
    check_trainer(sys.argv[1])
