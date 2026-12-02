# JacobLab_MouseDecision

Analysis and plotting code for the MouseDecision study (prelimbic cortex and mediodorsal thalamus during contextual response planning in mice), together with the numerical values plotted in each figure.

## Organization

- [`fig1/`](fig1/) – task performance and single-unit selectivity (Fig. 1)
- [`fig2/`](fig2/) – firing rates, dFR/dt, PEV, ZETA latencies and spike Granger causality (Fig. 2)
- [`fig3/`](fig3/) – SVM decoding, plan/defer hyperplane similarity and cross-epoch generalization (Fig. 3)
- [`fig4/`](fig4/) – demixed sparse component analysis and decoding from dominant units (Fig. 4)
- [`figS1/`](figS1/), [`figS3/`](figS3/), [`figS5/`](figS5/), [`figS6/`](figS6/) – supplementary figures
- [`src/`](src/) – shared modules (spike alignment, session handling, SVM pipeline, ZETA latency, plotting)
- [`tools/`](tools/) – repository utilities

Each figure folder contains the analysis/plotting code, an `export_source_data.py` script and a `source_data/` folder with one CSV per panel. [`SourceData.xlsx`](SourceData.xlsx) collects the same tables with one sheet per figure. [`FIGURE_MAP.md`](FIGURE_MAP.md) lists the code and table for every panel.

## Environment

Python 3 with numpy, scipy, pandas, scikit-learn, statsmodels, matplotlib, zarr and xarray. The dSCA environment is specified in [`fig4/environment.yml`](fig4/environment.yml). The notebooks and scripts use absolute paths of the analysis server; adjust them to the local directory structure before running.
