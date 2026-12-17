"""Load the author MiGCN `model.py` (commit 645b2bd) as a parity oracle.

The author files are copied into a temporary sandbox with ./log/ (required by utilty.py).
Only compatibility shims that do not change arithmetic are applied, all listed in SHIMS.
"""
import hashlib
import os
import shutil
import sys
import tempfile
import types

AUTHOR_SHA = {
    "model.py": "face75122cec061fc881da2d0ccd34acb7de4b6c0105070e24496566eaf4523d",
    "utilty.py": "ec39f91672fc89a9e9734a24641d79b87b14a7f38d12d80d0ed3b2096a6ca27f",
}
SHIMS = [
    # torch.sparse.FloatTensor legacy constructor -> identical sparse_coo_tensor
    ("utilty.py", "return torch.sparse.FloatTensor(indices, values, shape).to(device)",
     "return torch.sparse_coo_tensor(indices, values, shape).to(device)"),
    # GPUManager queries nvidia-smi; irrelevant on CPU
    ("utilty.py", "from gpu_manager import GPUManager", "GPUManager = lambda: None"),
    # Windows forbids ':' in the author's timestamped log filename (logging only)
    ("utilty.py", "time.strftime(\"%Y-%m-%d-%H:%M:%S\", time.localtime()) + '.log'",
     "time.strftime(\"%Y-%m-%d-%H-%M-%S\", time.localtime()) + '.log'"),
    # numpy.core is private in NumPy 2; the imported name is unused by model.py
    ("model.py", "from numpy.core.numeric import indices", ""),
]


def load_author(author_dir: str):
    sandbox = tempfile.mkdtemp(prefix="migcn_oracle_")
    os.makedirs(os.path.join(sandbox, "log"))
    for f, h in AUTHOR_SHA.items():
        src = os.path.join(author_dir, f)
        data = open(src, "rb").read()
        assert hashlib.sha256(data).hexdigest() == h, f"{f} is not the pinned author file"
        text = data.decode()
        for ff, old, new in SHIMS:
            if ff == f:
                assert old in text, (f, old)
                text = text.replace(old, new)
        open(os.path.join(sandbox, f), "w", newline="\n").write(text)
    old_cwd, old_argv = os.getcwd(), sys.argv
    os.chdir(sandbox)
    sys.argv = ["oracle"]
    sys.path.insert(0, sandbox)
    try:
        for m in ("utilty", "model"):
            sys.modules.pop(m, None)
        import model as author_model  # noqa
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
    return author_model, sandbox
