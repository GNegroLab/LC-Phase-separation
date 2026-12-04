# Project figures
From sims-final, with NumPy, SciPy and Matplotlib installed:

    python3 build_figures.py --output figures

This recreates the 16 pictures from the report.

# Data
Experiments are sorted by date then experiment. Each experiment directory contains a bash script 
that can be used to reproduce the simulation data.

# Code
Plotting and analysis scripts are grouped together under `figure_tools`. These have different flags
that can be called and used for a whole range of plot types. Each experiment contains a README with
information on the scripts used to analyse the given experiment.