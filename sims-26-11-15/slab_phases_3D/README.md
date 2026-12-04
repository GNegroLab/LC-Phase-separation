# Slab phases

The lateral dimensions are 64 by 64. Runs vary the slab height.
The three height-1 phase examples in the report are run 01 (isotropic),
run 11 (coexistence) and run 06 (nematic), all at step 10000.
The H = 64 coexistence and H = 1 lamellar runs stopped early.

From this folder on Linux:

    bash run_slabs.sh rerun
    python3 analyse.py results_retry1 --window 5 --output analysis

The analysis plots use the saved tab-separated .txt histories. On a rerun, use rerun
as the input and the analyser calculates histories from the VTK files.
The report figure builder plots the midplanes at heights 1, 4, 16 and 32.
