# Hardhat — structural analysis inside Houdini

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25189373.svg)](https://doi.org/10.5281/zenodo.25189373)

**Free.** Hardhat checks whether a structure holds, directly on Houdini geometry:
trusses, beams and frames, shells and solids. Drop it on your model, mark the
supports, set the loads and read the verdict: **HOLDS**, **TOO FLEXIBLE** or **FAILS**, and why.

No coding and no export to engineering software. Stress, deflection and buckling
come back as colours on the model and a plain-language report.

![Tower of Light - Hardhat result](docs/images/tower.jpg)

## Who it is for

Architects, computational designers, civil engineers and anyone in construction
who wants to check a structure **while designing it**, so ideas can be tested and
problems caught early, before a full engineering model exists.

## What it checks

- **Structure types:** truss, beam/frame, shell (plates, vaults, towers), solid (tetrahedral meshes)
- **Loads:** self-weight, extra dead load, floor/snow area loads, point loads (Hardhat Load node),
  wind pressure that grows with height (EN 1991-1-4, terrain categories)
- **Combinations:** up to 26 EN 1990 load combinations, including wind both ways and uplift
- **Steel members (EN 1993):** tension, compression buckling, lateral-torsional buckling, shear, N+M interaction
- **Timber (EN 1995)** members
- **Shells and solids:** von Mises stress, concrete cracking and crushing
- **Stability:** elastic critical factor of the whole structure, shell buckling
- **Serviceability:** deflection and sway limits
- **Supports:** reactions, uplift and an equilibrium self-check

## How it works

Hardhat is a Houdini plugin: a package with two nodes (the Analyzer and the Load helper) and a structural engine written in Python
(Houdini's own Python and NumPy; nothing extra to install). If SciPy is available it is used to speed up
large frame and truss models. The engine source is in [`src/hardhat_engine.py`](src/hardhat_engine.py).

1. Reads the geometry: lines become bars or beams, polygons become shells, tetrahedra become solids.
   Point groups mark supports and loaded areas. Attributes carry section sizes (`section`) or
   plate thickness (`thickness_mm`).
2. Beams and frames are solved by Hardhat's own stiffness-matrix solver.
   Trusses, shells and solids are written as [CalculiX](http://www.calculix.de/) input files, solved,
   and the results read back and mapped onto the original points.
3. Results are written back as point attributes (`stress_MPa`, `disp`, `util`), shown as a colour map
   with the deformed shape, plus a full report.

## Verification

**Hand calculations.** 24 textbook and hand-calculation cases (beams, columns, plates, trusses, wind,
timber) all agree within 4.2 %, most within 1 %; see section 11 of the [user guide](docs/Hardhat_User_Guide.pdf).

**Independent solver.** Eight models were rebuilt in [OpenSees](https://opensees.berkeley.edu)
and solved independently. For frames and trusses, displacements, reactions and member forces agree within
0.05 % across every node, member and load case, and buckling factors within 0.7 %. For shells, largest
displacements agree within 2.3 %, and within 5 % on the Kresge dome, whose point supports sit in thick edge strips.

| Model | Result | Hardhat / OpenSees |
|---|---|---|
| Two-storey steel frame, 90 members | displacements and forces identical; α_cr | 33.87 / 33.81 |
| Simply supported beam, 10 members | displacements and forces identical | no compression |
| Warren truss bridge, 139 members | within 0.003 %; α_cr | 85.79 / 85.21 |
| Lattice tower, 170 members | within 0.04 %; α_cr | 128.78 / 128.54 |
| Steel plate, 400 quads | largest displacement | 33.93 / 33.86 mm |
| Cylindrical vault, 750 quads | largest displacement | 4.98 / 5.10 mm |
| Isler shell (Deitingen), 1,024 triangles | largest displacement | 5.84 / 5.93 mm |
| Kresge Auditorium, 2,916 triangles | largest deflection, self-weight | 260 / 248 mm |

Full table, scripts and data to re-run it: [`verification/`](verification/README.md).

**Published analysis.** Kresge Auditorium deflections within 13–14 % of a published professional
finite-element analysis (see Case studies below).

## Install

**Requirements:** Houdini 19.0 or newer (Commercial, Indie or Apprentice).
TRUSS, SHELL and SOLID also need the free CalculiX solver (BEAM/FRAME needs nothing):

- Windows: [bConverged CalculiX](http://www.bconverged.com/) (found automatically) or any `ccx.exe`
- Linux: `apt install calculix-ccx`
- macOS: `brew install calculix-ccx`

**Steps (Houdini package, recommended):**

1. Download `Hardhat_vX.Y.Z.zip` from [Releases](https://github.com/IbrahimALD/hardhat-houdini/releases) and unzip it.
2. Copy `Hardhat.json` **and** the `Hardhat` folder, side by side, into the `packages` folder of your
   Houdini user folder (create it if it does not exist), for example `Documents/houdini19.0/packages`
   on Windows, `~/houdini19.0/packages` on Linux or `~/Library/Preferences/houdini/19.0/packages` on macOS.
3. Start Houdini. In a SOP network press **Tab** and type **Hardhat**. A **Hardhat** shelf (nodes,
   examples, user guide) can be added with the **+** on the shelf bar.
4. On the **Solver** tab leave *CalculiX Executable* empty and press **Check CalculiX**.
   It searches the usual install places and the system PATH. Only if it says "not found",
   point it at your `ccx.exe` / `ccx.bat`.

To update, replace `Hardhat.json` and the `Hardhat` folder. To remove Hardhat, delete them.

**Without the package:** download this repository and use **Assets > Install Asset Library...**
to pick `otls/hardhat.hda`.

Open `examples/Hardhat_Examples.hip` for seven ready-made examples (truss tower, truss bridge,
beam, two-storey frame, steel plate, shell vault, concrete pier).

## Five rules for a correct result

1. Model in metres, or set **Model Units** (cm / mm / ft / in).
2. Gravity is −Y. For a Z-up model set *Gravity direction* to (0, 0, −1).
3. Put a **Fuse SOP** before Hardhat: joints must share points.
4. Truss/beam = 2-point lines; shell = quads or triangles (15–20 across the span); solid = tet mesh
   (Tet Conform in Houdini 19.5+, Tetrahedralize in 19.0).
5. Supports are **point groups**, and every connected piece needs one.

## Case studies

Four real buildings, reconstructed in Houdini and analysed with Hardhat:

| | |
|---|---|
| ![Kresge](docs/images/kresge.jpg) | **Kresge Auditorium** (Eero Saarinen, MIT, 1955). Deflections within 13–14 % of a published professional finite-element analysis. |
| ![Los Manantiales](docs/images/candela.jpg) | **Los Manantiales** (Félix Candela, Mexico City, 1958). Forces collect in the groins, where the real roof has its steel-reinforced beams. |
| ![Deitingen](docs/images/isler.jpg) | **Deitingen service station** (Heinz Isler, 1968). Shell form-found in Houdini with a hanging cloth, then analysed. |
| ![Tower of Light](docs/images/tower.jpg) | **Tower of Light** (Tonkin Liu with Arup, Manchester, 2022). Design wind, storm wind and a lighter plate scheme: holds in all three. |

## Scope

Hardhat is a linear-elastic, design-stage tool. It does not cover connections, fatigue,
vibration, seismic, fire, foundations or reinforcement design, and it does not replace a
licensed structural engineer on a real project.

## Feedback

Open an issue with your Houdini version, a screenshot of the node and its report,
and the `.hip` file if something looks wrong.

## Licence

[MIT](LICENSE) © 2026 Ibrahim Alrashed — [ibrahimalrashed.xyz](https://ibrahimalrashed.xyz)

CalculiX is a separate program by Guido Dhondt and Klaus Wittig, distributed under its own licence (GPL);
it is not included in this repository.
