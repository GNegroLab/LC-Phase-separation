# L1 and kphi sweep

Twenty 256 by 256 runs, seed 24. All reached step 1000000, with fields
saved every 62500 steps. The saved results are in results_256_retry1.
Fourteen runs pass the five-frame energy plateau check. Larger penalties
generally leave fewer domains, with a nearly uniform composition at
L1 = 0.001 and kphi = 0.02.

Run here with Bash and GCC on Linux. Analysis needs NumPy and Matplotlib.

    bash run_kphivsL1_grid.sh rerun
    python3 plot_L1_kphi_variance.py results_256_retry1 --history --window 5 --no-show
    python3 plot_fourier_grid.py results_256_retry1 --step 1000000
    python3 plot_phi_grid.py results_256_retry1 --step 1000000

The first Python command calculates cluster counts, structure factors
and energy histories. The other two plot Fourier and composition maps.
Use rerun in place of results_256_retry1 for new results.

The two anomaly folders contain the appendix inputs. The folder named
seed_25 records seed 24 and matches the main sweep snapshot.

To repeat the seed-1 anomaly from this folder:

    mkdir -p rerun_seed_1
    gcc -O2 -std=gnu99 results_256_seed_1/Qrho_kphivsL1.c -o rerun_seed_1/simulation -lm
    (cd rerun_seed_1; ./simulation 0.001 0.02 1 1000000 62500 > run.log 2>&1)
