"""Collect the per-panel CSV tables of every figure into SourceData.xlsx (one sheet per figure).

Within a sheet, the tables of the figure are stacked vertically; each table starts with a row
holding its file name, followed by its header and values, and is separated from the next table
by one empty row.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ['fig1', 'fig2', 'fig3', 'fig4', 'figS1', 'figS3', 'figS5', 'figS6']
SHEET = {f: f.replace('fig', 'Fig') for f in FIGURES}

with pd.ExcelWriter(ROOT / 'SourceData.xlsx', engine='openpyxl') as xw:
    for fig in FIGURES:
        row = 0
        for csv in sorted((ROOT / fig / 'source_data').glob('*.csv')):
            df = pd.read_csv(csv)
            pd.DataFrame([[csv.stem]]).to_excel(xw, sheet_name=SHEET[fig], startrow=row, index=False, header=False)
            df.to_excel(xw, sheet_name=SHEET[fig], startrow=row + 1, index=False)
            row += len(df) + 3
