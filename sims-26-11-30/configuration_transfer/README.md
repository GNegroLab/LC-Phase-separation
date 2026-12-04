# 64 by 64 configuration transfers

The source fields were taken at step 3000000. Each branch ran another
3000000 steps with output every 62500. The A, B and C profile
.dat files are the inputs. The reference .txt files are the original energy
histories. A to A, B to B and C to C are unchanged-parameter controls.

From this folder on Linux:

    bash run_transfer.sh rerun
    python3 ../../figure_tools/analyse_transfer.py results_transfer_retry --output analysis

The Python command measures the branches and plots the paired energy
histories. Use rerun as the input to analyse the reruns.
