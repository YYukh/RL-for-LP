"""Load a compiled kernel by source version, including in an existing notebook kernel."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import importlib.util
import sys


@lru_cache(maxsize=1)
def kernel():
    import pyximport
    from pyximport.pyximport import build_module

    source = Path(__file__).with_name('numerics.pyx')
    signature = sha256(source.read_bytes() + source.with_suffix('.pyxbld').read_bytes()).hexdigest()[:12]
    name = 'clmm_numerics_' + signature
    if name not in sys.modules:
        cache = Path(__file__).parents[1] / '.cache/cython'
        pyximport.install(build_dir=str(cache), language_level=3)
        library = build_module(name, str(source), pyxbuild_dir=str(cache), language_level=3)
        spec = importlib.util.spec_from_file_location(name, library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]
