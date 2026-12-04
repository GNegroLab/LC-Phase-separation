# Figure 4 anchoring runs

Five 256 by 256 runs, seed 24. The target was 2000 steps with a frame
every 200 steps. The W = -0.03 and W = 0.06 runs stopped early.
Step 600 is saved for all five cases. At that step the two strong
anchoring cases show bands, while the W = 0 case has no clear bands.

Run here with Bash and GCC on Linux. Analysis needs NumPy and Matplotlib.

    bash run_figure4.sh rerun
    python3 analyse.py results_grid --step 600

The Python command plots the composition at step 600 and the energy
and composition variance through time. It also writes the plateau
checks. Use rerun in place of results_grid to analyse a new run.
