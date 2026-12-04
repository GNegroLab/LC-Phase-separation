# 256 by 256 configuration transfers

The source fields were taken at step 1000000. Each branch ran another
100000 steps with output every 5000. The A, B and C profile
.dat files are the inputs. The reference .txt files are the original energy
histories. A to A, B to B and C to C are unchanged-parameter controls.

From this folder on Linux:

    bash run_transfer.sh rerun
    python3 ../../figure_tools/analyse_transfer.py results_transfer_retry2 --output analysis

The Python command measures the branches and plots the paired energy
histories. Use rerun as the input to analyse the reruns.
