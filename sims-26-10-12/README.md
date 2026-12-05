# Interface thickness

Tanh fit and analysis for each interface test

    for case in k0.0125 k0.025 k0.05 k0.1; do
        python3 interface_profile.py "$case/Qtensor_100000.txt" --kphi "${case#k}" --output-dir "$case/interface_analysis"
    done
    python3 interface_profile.py --compare-summaries k*/interface_analysis/interface_summary.csv

Plot the composition at final timestep for a chosen interface

    python3 plot_qtensor.py k0.05/Qtensor_100002.txt --output-dir interface_maps
