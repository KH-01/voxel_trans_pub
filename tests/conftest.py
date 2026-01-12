from __future__ import annotations

import sys
from pathlib import Path


def _add_src_to_syspath() -> None:
    # tests/ の1つ上がプロジェクトルート
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


_add_src_to_syspath()
