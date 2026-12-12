"""Keep project caches and temporary outputs beside the project, not on C:."""
import os
from pathlib import Path
import tempfile

WORKSPACE = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get('FITNESS_CACHE_DIR',str(Path(__file__).resolve().parents[1]/'cache')))
for name, directory in {
    'TEMP': CACHE/'tmp', 'TMP': CACHE/'tmp', 'TMPDIR': CACHE/'tmp',
    'MPLCONFIGDIR': CACHE/'matplotlib', 'TORCH_HOME': CACHE/'torch',
    'HF_HOME': CACHE/'huggingface', 'XDG_CACHE_HOME': CACHE/'xdg',
    'PIP_CACHE_DIR': CACHE/'pip', 'NUMBA_CACHE_DIR': CACHE/'numba',
}.items():
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(directory)
tempfile.tempdir = str(CACHE/'tmp')
