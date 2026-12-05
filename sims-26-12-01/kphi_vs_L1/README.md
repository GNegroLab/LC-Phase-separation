# Refined 64 by 64 L1 and kphi grid

Analyse the main grid and plot the composition and directors at step 3000000

    python3 ../../figure_tools/plot_L1_kphi_variance.py results_64_3m_refined --history --window 5 --no-show --output analysis/main_grid.png
    python3 ../../figure_tools/plot_phi_grid.py results_64_3m_refined --step 3000000 --output analysis/composition.png
