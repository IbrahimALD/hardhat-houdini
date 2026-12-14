# Verification against OpenSees

Eight Hardhat models (four frames and trusses, four shells) are rebuilt in [OpenSees](https://opensees.berkeley.edu)
(OpenSeesPy) and solved independently. Geometry, sections, supports and the exact load vectors of each load case
are exported from Hardhat, so the comparison checks the solvers. Load generation (wind pressure, load combinations) is checked by the hand
calculations in the user guide.

## Frames and trusses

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

## Shells

Hardhat solves shells with CalculiX quadratic elements (S8R quads, S6 triangles) on the mesh the user draws.
OpenSees solves the same shells with linear elements (`ShellMITC4`, `ASDShellT3`) on a mesh refined r × r,
so the two answers come from different programs, element formulations and meshes. Both element families are
Reissner-Mindlin (they include transverse shear deformation). Loads are the exact face loads Hardhat builds,
plus self-weight.

| Model | Quantity | Hardhat | OpenSees | Difference |
| --- | --- | --- | --- | --- |
| Steel plate, 20 mm, 400 quads (r = 4) | Largest displacement, live load | 33.93 mm | 33.86 mm | +0.2 % |
| | Von Mises stress at that point | 57.8 MPa | 57.5 MPa | +0.5 % |
| Cylindrical vault, 10 mm, 750 quads (r = 4) | Largest displacement, dead load | 4.98 mm | 5.10 mm | −2.3 % |
| Isler shell (Deitingen), 1,024 triangles (r = 4) | Largest displacement, dead / live load | 4.60 / 5.84 mm | 4.66 / 5.93 mm | −1.3 % / −1.5 % |
| | Von Mises stress at that point, live load | 2.21 MPa | 2.24 MPa | −1.3 % |
| Kresge Auditorium, 89 mm shell with 450 mm edge strips, 2,916 triangles (r = 3) | Largest displacement, dead / live load | 273.5 / 138.3 mm | 260.6 / 131.8 mm | +4.9 % / +4.9 % |
| | Largest vertical deflection, dead / live load | 260.3 / 131.6 mm | 248.0 / 125.4 mm | +5.0 % / +5.0 % |
| | Von Mises stress at that point, live load | 21.0 MPa | 20.2 MPa | +4.1 % |

Support reactions equal the applied load in both programs for every case.

**Kresge.** The dome stands on three point supports inside its thick edge strips, so the result converges
slowly. OpenSees gives 219, 247 and 261 mm (dead load) at r = 1, 2, 3, approaching Hardhat's 273 mm from below.
Refining the CalculiX mesh twice moves Hardhat's own answer by only 1 % (138.3 → 139.7 mm, live load). With
Kirchhoff triangles (`ShellDKGT`), which ignore transverse shear, OpenSees gives 188 mm. Shear deformation of
the 450 mm strips around the supports is a real part of this structure's response.

**Stresses.** Hardhat reports CalculiX's nodal surface stresses. The OpenSees script takes the largest
surface value over each element's integration points. These recover stress differently, so peak and
90th-percentile values differ more than displacements do: within 7 % on the flat plate and up to 22 % on the curved shells.
The vault's live-load stresses, all below 1 MPa, differ by about 30 %. Where both programs evaluate the
same point (the point of largest displacement), stresses agree within 5 % except on the vault.

The shell comparison found one bug in v2.0.1, fixed in v2.0.2: where a shell's `thickness_mm` attribute was
more than about 1.5 times the asset's thickness parameter, surface stresses on the thicker faces were not
read back and the mid-surface value was shown instead (Kresge's strips: about 2.7 times too low). Displacements,
reactions and buckling factors were not affected.

## OpenSees modelling

- Frames: `elasticBeamColumn` elements with exact `beamUniform` member loads, one element per member for statics.
- Trusses: `Truss` elements.
- Buckling: tangent stiffness with a P-Delta transformation (members split into eight elements; truss bars as
  P-Delta bars with negligible bending stiffness). The critical factor solves (K0 − λ G) φ = 0 with
  G = K0 − K(reference load).
- Shells: `ShellMITC4` quads and `ASDShellT3` triangles with `ElasticMembranePlateSection`, every face
  subdivided r × r; face loads spread over each face by area.
- Pinned and roller supports carry the same negligible rotational spring Hardhat uses (it only removes the free
  twist of a simply supported beam).

## Re-running

```
# from the repository root; exporting needs Houdini and CalculiX
hython verification/export_models.py      # frames and trusses
hython verification/export_shells.py      # example shells (plate, vault)

# solve in OpenSees and compare (Python 3 with numpy, scipy, openseespy)
pip install openseespy numpy scipy
python verification/compare_opensees.py
python verification/compare_shells.py verification/hardhat_shells.json steel_plate,vault_roof,isler 4
python verification/compare_shells.py verification/hardhat_shells.json kresge 1,2,3
```

`hardhat_models.json` and `hardhat_shells.json` hold the exported models, loads and Hardhat results (the Isler
and Kresge shells are included as exported data). `comparison_results.json` and
`shell_comparison_results.json` are the data behind the tables above.
