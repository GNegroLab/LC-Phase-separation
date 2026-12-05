# Earlier 64 by 64 L1 and kphi grid

Analyse the saved grid and plot the composition and directors at step 3000000

    python3 ../../figure_tools/plot_L1_kphi_variance.py results_64_3m_retry2 --history --window 5 --no-show --output analysis/grid.png
    python3 ../../figure_tools/plot_phi_grid.py results_64_3m_retry2 --step 3000000 --output analysis/composition.png
