"""
POST-HOC DIAGNOSTIC, NOT REGISTERED (RESEARCH_FINDINGS.md "第十五輪 FC", after the registered run).

  python scripts/diag_ta_fewcoins_gross.py 1h|4h

The frozen round-15 report (prereg_ta_fewcoins.py) with the cost set to 0 for the trades AND the benchmark.
Question: is "picking coins helps" (S3) a mechanical effect of the cost? Excess R contains the term
  -cost * (1 / risk at the signal bar - mean of 1 / risk over all bars of the month),
which is positive whenever signals fire at high ATR and is larger on low-volatility coins. With cost = 0
that term is gone; if S1 / S2 / S3 are unchanged, the differences between coins are in the gross timing.
Same seeds as the registered run. Writes no CSV (the registered run's files are left alone); the pipeline
check against earlier rounds is skipped because those numbers are net of cost.
"""
import os
import sys

mode = sys.argv[1] if len(sys.argv) > 1 else ''
sys.argv = ['prereg_ta_fewcoins.py', mode]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import prereg_ta_library as T  # noqa: E402

T.COST = 0.0
pd.DataFrame.to_csv = lambda self, *a, **k: None
import prereg_ta_fewcoins as F  # noqa: E402

F.REF = {'1h': [], '4h': []}
print('##### POST-HOC DIAGNOSTIC, NOT REGISTERED: cost = 0 for trades and benchmark (gross R, gross excess) #####')
F.main()
