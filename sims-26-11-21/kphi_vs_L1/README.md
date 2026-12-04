# 64 by 64 L1 and kphi sweep

This is the earlier sweep shown in the appendix and used for the 64 by 64 transfers.
Twenty runs used seed 24 and reached 3000000, saving every 62500 steps.

From this folder on Linux:

    bash run_kphivsL1_grid.sh rerun
    mkdir -p analysis
    python3 ../../figure_tools/plot_L1_kphi_variance.py results_64_3m_retry2 --history --window 5 --no-show --output analysis/sweep.png
    python3 ../../figure_tools/plot_phi_grid.py results_64_3m_retry2 --step 3000000 --output analysis/composition.png

The first Python command measures clusters, spectra and energy.
The second plots the saved composition and directors.
Use rerun in place of results_64_3m_retry2 to analyse the reruns.
