# tunnel1d: two schemes for train-induced tunnel flow on one physical model

Program and data of the paper

> M. Saad TODO(co-authors), *Comparison of finite-volume and characteristics schemes for subsonic and
> choked train-induced tunnel flows*. Manuscript submitted for publication, 2026.

The paper computes the same flows with two kinds of scheme and compares them with exact solutions:

- a **finite-volume scheme** in conservation form (HLLC flux, MUSCL reconstruction, two-stage
  Runge-Kutta steps), and
- the **method of characteristics** on a fixed grid, with linear, cubic or limited cubic interpolation.

Both take their physics from one file, so any difference between their results comes from the scheme.
This archive holds the program, every run of the paper, and the scripts that turn the runs into its
tables and figures.

The method of characteristics here is the plain fixed-grid form, with the vehicle as a smooth change of
cross-section. Programs that treat the ends of the vehicle as moving boundaries with a rule for
choking are a different method and are not represented.

## What is here

```
program/
  tunnel1d/            the package (NumPy only)
    model.py             the physics: gas, tunnel, vehicle shape and motion, friction
    fv_hllc.py           the finite-volume scheme
    moc.py               the method of characteristics
    driver.py            runs either scheme and records the same outputs for both
    exact.py             exact solutions: shock tube, smooth wave, vehicle below and above the critical speed
    cases.py             the cases
  example.py           a first run, three minutes
  check_exact.py       both schemes against the exact solutions
  run_case.py          one case with one scheme
  run_batch.py         a list of runs, several at a time
  jobs_*.txt           the run lists of the paper
  frame_test.py        each scheme started from the exact choked solution, on two grids (Section 6.5)
  steady_friction.py   steady flow past the vehicle with friction (Appendix C)
  onset_friction.py    onset of choking against friction (Appendix C.3)
  analyse_tube.py, paper_numbers.py, make_tables.py, make_figures.py, fig_onset_friction.py, paperlib.py
                       from the saved runs to the numbers, tables and figures of the paper
data/
  runs/                248 result files, one per run
  tables/              values worked out from the runs, and the printed output of the scripts
  checks/              output of check_exact.py
figures/               the figures of the paper (PDF and PNG)
tables/                the tables of the paper (LaTeX)
```

The governing equations are in the header of `model.py`, the update formula of each scheme in the
header of its file.

The program was written with a generative AI tool, as Section 3 of the paper states, and was checked
against the exact solutions of `exact.py`.

## What you need

Python 3.11 with NumPy, and Matplotlib for the figures. The program itself needs no installation:
run the scripts from the folder `program/`.

```
pip install -r requirements.txt
cd program
```

## A first run

```
python example.py
```

This runs the vehicle of the paper at 600 km/h in the long tunnel on the 4 m grid, once with each kind
of scheme, and prints the settled values beside the exact solution. It takes about three minutes and
should print:

```
                                      exact      finite   character-
                                                 volume       istics
pressure ahead of the nose [Pa]        3376        3420         3388
pressure behind the tail   [Pa]        -972        -987       -12902
mass flow past the vehicle [kg/s]     476.6       475.2        476.3
drag                       [kN]       68.65       69.65       113.87
largest relative Mach number                       1.43         2.12
```

The vehicle is above the critical speed (407.6 km/h), so the flow past it is choked and a shock stands
on its tail. The finite-volume scheme holds that shock. The characteristics scheme loses it, and the
pressure behind the tail and the drag come out wrong. `python example.py 395 2` (about ten minutes)
shows the other side: below the critical speed the limited cubic characteristics scheme is the more
accurate of the two.

## From the saved runs to the tables and figures

The folder `data/runs/` holds every run, so the tables and figures can be rebuilt without running a
case again. All of it takes about a minute.

```
python analyse_tube.py          # long-tunnel runs against the exact solution -> data/tables/tube_metrics.csv
python make_tables.py           # Tables 1 and 3 to 8 -> tables/
python make_figures.py          # Figures 1 to 12 -> figures/     (python make_figures.py 5 6 for two of them)
python fig_onset_friction.py    # Figure C.1
python paper_numbers.py         # the numbers quoted in the text that are in no table
```

| In the paper | Made by | From |
|---|---|---|
| Fig. 1 | `make_figures.py` | a sketch of the two methods, no data |
| Fig. 2, Fig. 3, Table 4 | `make_figures.py`, `make_tables.py` | the exact solutions (`exact.py`) |
| Fig. 4, Table 1 | the same | `data/checks/check_exact_sod_wave.json` |
| Table 2 | the case, set in `cases.py` | |
| Fig. 5, Table 3 | the same | benchmark runs `thermo1_*`, `thermo3_*` |
| Fig. 6, 7, 9; Tables 5, 6 | the same | long-tunnel runs `tube_v*` |
| Fig. 8 | the same | long-tunnel runs with a wide record, `tube_v460_*_wide` |
| Fig. 10, Table 7 | the same | `data/tables/frame_test_*.json` |
| Fig. 11, 12; Table 8 | the same | closed-tunnel runs `fast1_*`, `fast3_*` |
| Fig. C.1 | `fig_onset_friction.py` | `data/tables/onset_friction.json` |
| Numbers in the text | `paper_numbers.py`, `steady_friction.py` | the runs; output kept in `data/tables/*.txt` |

## Running everything again

A run whose result file exists is skipped, so move `data/runs/` aside first. On 12 processes of a
laptop the whole set takes about ten hours.

```
python check_exact.py sod wave              # verification, Table 1 and Fig. 4
python run_batch.py jobs_A.txt 12           # long tunnel, 4 m and 2 m grids
python run_batch.py jobs_B.txt 12           # long tunnel on 1 m and with friction, closed tunnel, benchmark
python run_batch.py jobs_bench_4m.txt 8     # benchmark on 4 m
python run_batch.py jobs_closed_1m.txt 3    # closed tunnel at 380 km/h on 1 m
python run_batch.py jobs_wide.txt 4         # 460 km/h with a wide record behind the vehicle
python run_batch.py jobs_long.txt 7         # 60 s at constant speed (Appendix B)
python run_batch.py jobs_long2.txt 2
python frame_test.py vehicle 420            # Section 6.5; also: vehicle 460, vehicle 600, extras,
                                            #   tail, shock, profile 460  (5 to 25 minutes each)
python steady_friction.py                   # Appendix C
python onset_friction.py                    # Appendix C.3, about 10 minutes
```

`jobs_settings.txt` repeats the twelve runs with changed settings that are also in `jobs_B.txt`.
`frame_test.py` and `steady_friction.py` print their results; the printed text of the paper's runs
is kept in `data/tables/`. Both schemes are deterministic: on the machine of the paper a run made
again gives the saved arrays bit for bit.

One run by hand:

```
python run_case.py tube hllc 2 --speed 600          # case, scheme, cell size in m
python run_case.py fast3 moc-cubic 2 --speed 380
```

Cases: `thermo1`, `thermo3` (the closed tunnel of the 1998 benchmark at 320 km/h, without and with
friction), `fast1`, `fast3` (the same tunnel at a higher top speed, `--speed`), `tube` (the long
tunnel; the vehicle reaches `--speed` and holds it). Schemes: `hllc`, `moc-linear`, `moc-cubic`,
`moc-cubiclim`. `python run_case.py -h` lists the options.

## The result files

`data/runs/<case>[_v<speed>][_fric]_<scheme>_dx<cell size>[_<tag>].npz`, read with `numpy.load` or
with `paperlib.load`. Each holds:

| Key | What |
|---|---|
| `t`, `speed`, `x_tail` | time, vehicle speed, position of the tail tip, every 0.1 s |
| `mass`, `energy`, `work` | total air mass, total energy, and the work the vehicle has done on the air |
| `mach_rel_max`, `xi_mach` | largest Mach number relative to the vehicle alongside it, and where |
| `T1_p` ... `T5_p` (also `_rho`, `_u`) | records at fixed points of the closed tunnel |
| `Vb_p`, `V1_p` ... `V4_p`, `Vm_p`, `Va_p` (also `_rho`, `_u`, `_A`, `_mdot_rel`) | records at points that move with the vehicle; `Vb` is 100 m behind the tail, `Vm` at mid-body, `Va` 100 m ahead of the nose |
| `win_t`, `win_xi`, `win_rho`, `win_u`, `win_p` | the flow in a window that moves with the vehicle |
| `x`, `rho`, `u`, `p_field` | the last field |
| `meta` | the case, the scheme and its settings, as JSON; `failed_at` is the time at which a run broke down |

Units are SI. In `data/tables/tube_metrics.csv` every value is a mean over the last 4 s of the run.
Thirty-two long-tunnel runs with friction (`tube_v*_fric_*`) are in the lists; the paper uses
fourteen of them (Appendix C).

## What the program audits

- **Mass**: the total air mass in the tunnel. In a closed tunnel it must not change.
- **Energy**: the total energy of the air minus the work the vehicle has done on it. With closed ends
  and adiabatic walls it must not change.
- **Mass flow relative to the vehicle** at points that move with it: the same at all points once the
  flow is steady.
- **Drag**: the work of the vehicle per unit time, divided by its speed.

In the finite-volume scheme the first two hold to round-off by construction. In the method of
characteristics they are measured from the node values.

## Licence and citation

The program is under the MIT licence (file `LICENSE`). If you use it or its data, please cite the
paper; `CITATION.cff` has the details.
