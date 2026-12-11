"""FastAPI gateway and Celery distributed worker package."""

from pathlib import Path
import sys

# Allow importing sibling `ml_pipeline` regardless of whether commands run from
# repository root or from inside `/backend`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
