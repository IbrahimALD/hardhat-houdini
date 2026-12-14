# Verification against OpenSees

Four Hardhat example models are rebuilt in [OpenSees](https://opensees.berkeley.edu) (OpenSeesPy) and solved independently.
Geometry, sections, supports and the exact load vectors of each load case are exported from Hardhat, so the
comparison checks the solvers. Load generation (wind pressure, load combinations) is checked by the hand
calculations in the user guide.

## Results

Across every node, member and load case, displacements, support reactions and member forces agree within 0.05 %
(frames to machine precision). Elastic critical load factors agree within 0.7 %.

| Model | Quantity | Hardhat | OpenSees | Difference |
| --- | --- | --- | --- | --- |
| Two-storey steel frame, 90 members | Sway under wind | 5.359 mm | 5.359 mm | < 0.001 % |
| | Largest axial force, dead load | 111.47 kN | 111.47 kN | < 0.001 % |
| | Largest bending moment, dead load | 21.762 kNm | 21.762 kNm | < 0.001 % |
| | α_cr, gravity / wind combination | 33.87 / 39.67 | 33.81 / 39.58 | +0.2 % / +0.2 % |
| Simply supported beam, 10 members | Sag under live load | 12.761 mm | 12.761 mm | < 0.001 % |
| | Largest bending moment, live load | 125.00 kNm | 125.00 kNm | < 0.001 % |
| Warren truss bridge, 139 members | Largest displacement, dead load | 29.185 mm | 29.185 mm | < 0.001 % |
| | Largest axial force, dead load | 1,463.6 kN | 1,463.6 kN | 0.003 % |
| | α_cr, gravity / wind combination | 85.79 / 99.42 | 85.21 / 98.83 | +0.7 % / +0.6 % |
| Lattice tower, 170 members | Sway under wind | 113.41 mm | 113.41 mm | < 0.001 % |
| | Largest axial force, wind | 686.78 kN | 686.78 kN | 0.04 % |
| | α_cr, gravity / wind combination | 128.78 / 99.92 | 128.54 / 99.63 | +0.2 % / +0.3 % |

Hardhat solves trusses with CalculiX, so truss results compare two separate programs. The small buckling
differences come from discretisation (two elements per member in the Hardhat frame example, eight in OpenSees).

## OpenSees modelling

- Frames: `elasticBeamColumn` elements with exact `beamUniform` member loads, one element per member for statics.
- Trusses: `Truss` elements.
- Buckling: tangent stiffness with a P-Delta transformation (members split into eight elements; truss bars as
  P-Delta bars with negligible bending stiffness). The critical factor solves (K0 − λ G) φ = 0 with
  G = K0 − K(reference load).
- Pinned and roller supports carry the same negligible rotational spring Hardhat uses (it only removes the free
  twist of a simply supported beam).

## Re-running

```
# 1. export models, loads and Hardhat results (needs Houdini and CalculiX), from the repository root
hython verification/export_models.py

# 2. solve in OpenSees and compare (needs Python 3 with numpy, scipy, openseespy)
pip install openseespy numpy scipy
python verification/compare_opensees.py
```

`hardhat_models.json` and `comparison_results.json` are the data behind the table above.
