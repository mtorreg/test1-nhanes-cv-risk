"""macOS: make XGBoost find OpenMP by copying the libomp that ships inside scikit-learn's wheel
into the interpreter's lib directory (one of XGBoost's rpath entries). No Homebrew needed.

A copy (not a symlink) keeps working if this project's virtual environment is deleted, since the
interpreter may be shared with other projects."""

import shutil
import sys
from pathlib import Path

import sklearn

source = Path(sklearn.__file__).parent / ".dylibs" / "libomp.dylib"
target = Path(sys.base_prefix) / "lib" / "libomp.dylib"

if not source.exists():
    sys.exit(f"libomp not found in scikit-learn wheel: {source}")
if target.is_symlink():
    target.unlink()
shutil.copy2(source, target)
print(f"Copied {source} -> {target}")
