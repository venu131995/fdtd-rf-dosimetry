# 3-D FDTD for RF Dosimetry, Verified against Mie Theory and the IEEE 1528 Validation Dipole

A finite-difference time-domain solver written from scratch, checked against an exact solution and against the
standard system-validation set-up used by SAR laboratories, with the remaining error stated.

## In short

| Question | Answer |
|---|---|
| Does the solver reproduce an exact solution? | Head-tissue sphere (radius 50 mm; 3GPP TS 34.114 head targets: eps_r 41.5, sigma 0.97 S/m at 900 MHz; 40.0, 1.40 S/m at 1800 MHz) in a 1 V/m plane wave, against Mie theory: interior field (cells more than 2 cells inside the surface) **3.7 %, 2.9 %, 2.4 %** relative L2 error at 5, 3.3 and 2.5 mm cells (900 MHz); **2.7 %, 1.8 %** at 1800 MHz and 2.5, 1.67 mm. Over the whole sphere, including the staircased surface layer, 5.7 %, 4.4 %, 3.7 % (900 MHz) and 4.2 % at 2.5 mm (1800 MHz). Absorbed power +6.1 %, +5.3 %, **+3.9 %** (900 MHz); +1.7 %, +2.1 % (1800 MHz). |
| Why not faster convergence? | The sphere is staircased onto the cubic grid, a first-order error at the surface where the field is strongest; conformal or sub-cell averaging would be the next step. |
| IEEE 1528 system validation | Dipole of nominal length 149 mm with a one-cell gap feed (on the grid the wire spans a whole number of cells: 153, 152.5 and 150 mm at 3, 2.5 and 2 mm cells), axis 15 mm above a flat phantom (2 mm shell, eps_r 3.7; head liquid 41.5 / 0.97 S/m; 0.4 wavelength across the dipole by 0.6 wavelength along it, 150 mm deep), 900 MHz, normalised to 1 W accepted power: **1 g peak spatial-average SAR 10.93, 10.76, 10.58 W/kg** at 3, 2.5 and 2 mm cells against the 10.8 W/kg target (**+1.2 %, -0.4 %, -2.0 %**, all within the 10 % validation tolerance; the averaging cube must be a whole number of cells, so at 3 mm it is 9 mm (0.73 g), while at 2.5 and 2 mm it is the exact 10 mm, 1 g cube); 10 g 6.87, 6.65, 6.75 W/kg (a coarse 5 mm grid gives 9.73 W/kg for 1 g and 6.53 W/kg for 10 g). The input impedance moves with the cell size (48.6 - j9.8, 46.7 - j1.1, 42.1 + j19.1 Ohm), because the gridded wire length, the one-cell feed gap and the wire radius all change with the grid; the SAR per accepted watt is much less sensitive. |
| Does the dipole conserve power? | At 3 mm cells, 85.4 % of the accepted power is absorbed in the liquid (conduction loss on the grid edges) and 14.5 % leaves through a closed box just inside the PML; the two add up to the accepted power within **0.14 %** (0.24 % at 5 mm). The flux through a box 3 cells further in differs by 0.05 %. Evaluated from cell-centre fields, as for the SAR, the absorbed power is 3.5 % lower than on the edges at 3 mm (10 % at 5 mm), so the SAR, which uses cell-centre fields, is biased low on coarse grids. |
| Is the plane-wave source clean? | Total-field/scattered-field leakage below 1 % of the incident field (test). |

## Solver (`src/rfdtd`)

* **Yee scheme** on a uniform cubic grid, Courant number 0.99/sqrt(3); lossy, non-magnetic media with eps_r and
  sigma averaged onto each edge and a semi-implicit conductivity update.
* **Convolutional PML** (Roden and Gedney 2000) on all faces, polynomial grading, small CFS alpha.
* **Total-field/scattered-field** plane wave fed by a 1-D auxiliary Yee grid with the same dx and dt, so its
  numerical dispersion matches the 3-D grid along the propagation axis.
* **Phasors** by a running DFT over the last periods; fields averaged from edges to cell centres.
* **Mie theory** (Bohren and Huffman 1983): internal field from the vector spherical harmonics with the c_n, d_n
  coefficients, and the absorption cross-section from a_n, b_n.
* **Dipole**: thin wire as zeroed E edges, gap source, feed current from the loop integral of H around the gap,
  accepted power 0.5 Re(V I*), SAR = sigma |E|^2 / (2 rho) with rho = 1000 kg/m3, cube averages over cubes fully
  inside the liquid (1 g: 10 mm cube; 10 g: 21.5 mm, rounded to whole cells).

## Verification (`pytest tests`, 4 tests)

| Check | Result |
|---|---|
| Mie internal field in the small-sphere limit, 3/(eps_r + 2) | 1e-6 |
| Mie absorption cross-section vs volume integral of sigma |E|^2 / 2 of the Mie internal field | within 1 % |
| TF/SF plane wave in an empty grid: amplitude inside, leakage outside | 1 +- 2 %; below 1 % |
| Cube averaging only over cubes inside the medium | exact |

## Limitations

* Staircased geometry (first-order surface error), uniform grid, pure Python/NumPy (a 1.1 M-cell dipole run takes
  15 minutes on one core, 2.9 M cells 52 minutes); a GPU or C++ kernel and sub-cell averaging are the obvious extensions.
* The dipole SAR falls steadily with refinement (1 g: 10.93, 10.76, 10.58 W/kg) instead of settling, because each grid
  models a slightly different antenna: the wire length (153 to 150 mm), the one-cell feed gap and the wire radius are tied
  to the cell. A fixed-length, sub-cell feed model would separate discretisation error from geometry change.
* The wire dipole is thinner than the 3.6 mm reference dipole; the cube averaging follows the spirit of
  IEC/IEEE 62209-1528 but not every detail (no extrapolation to the phantom surface).
* The 10 g target of IEEE 1528 is not compared here, because I could not verify its value from a primary source.

## Run

    pip install -r requirements.txt
    python scripts/mie_study.py        # sphere vs Mie, about 50 min on one core
    python scripts/dipole_study.py     # IEEE 1528 dipole, 5 / 3 / 2.5 / 2 mm cells, about 95 min
    python scripts/dipole_study.py 3 --power-balance   # one cell size, with the power balance
    pytest tests

Results: `results/mie_study.json`, `results/dipole_study.json`.
