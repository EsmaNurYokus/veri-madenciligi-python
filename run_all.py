"""Tum asamalari sirayla calistirir: python run_all.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import s01_kesifsel_analiz, s02_regresyon, s03_siniflandirma, s04_kumeleme, s05_birliktelik  # noqa: E402

for mod in (s01_kesifsel_analiz, s02_regresyon, s03_siniflandirma, s04_kumeleme, s05_birliktelik):
    print(f"\n>>> {mod.__name__}")
    mod.main()
