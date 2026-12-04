# Interface thickness

Four 128 by 128 runs with kphi = 0.0125, 0.025, 0.05 and 0.1.
Each folder has its own C source with kphi set in the code. The fitted
widths from step 100000 run from about 1.99 to 5.76 cells. L squared
scales with kphi, with a fitted slope of 331.0 (theory: 333.3).

Run here with Bash and GCC. Analysis needs NumPy, SciPy and Matplotlib.

    bash run_interface.sh rerun

Fit the saved profiles and compare the widths:

    for case in k0.0125 k0.025 k0.05 k0.1; do
        python3 interface_profile.py "$case/Qtensor_100000.txt" --kphi "${case#k}" --output-dir "$case/interface_analysis"
    done
    python3 interface_profile.py --compare-summaries k*/interface_analysis/interface_summary.csv

Plot the saved composition map at kphi = 0.05:

    python3 plot_qtensor.py k0.05/Qtensor_100002.txt --output-dir interface_maps

For reruns, prefix the input case paths with rerun/.
