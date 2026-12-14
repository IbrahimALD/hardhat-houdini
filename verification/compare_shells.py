"""Rebuild Hardhat SHELL models in OpenSees on a refined mesh and compare static results.

Hardhat solves shells with CalculiX quadratic elements (S8R/S6) on the original mesh. Here every face is
subdivided r x r and solved with OpenSees linear shells (ShellMITC4 quads, ASDShellT3 triangles). Both are
Reissner-Mindlin elements, like S8R/S6, so transverse shear deformation is included on both sides; this
matters where shells are thick relative to their span, e.g. the 450 mm edge strips of the Kresge model.
The two results come from independent programs and element formulations. Loads are the exact face loads
Hardhat builds (area loads, wind) plus self-weight, spread uniformly over each face.

    python compare_shells.py [data.json] [model,model] [r,r]
    python compare_shells.py hardhat_shells.json steel_plate,vault_roof,isler 4
    python compare_shells.py hardhat_shells.json kresge 1,2,3
"""
import json, os, sys
import numpy as np
import openseespy.opensees as ops

HERE = os.path.dirname(os.path.abspath(__file__))
GRAV = 9.81


def face_area(P):
    if len(P) == 3: return 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
    return 0.5 * np.linalg.norm(np.cross(P[2] - P[0], P[3] - P[1]))


def refine(rec, r):
    """Sub-mesh: nodes (dedup by edge parameter), sub-faces with parent face, and per-node support flags."""
    V = np.array(rec["V"]); faces = rec["faces"]
    nodes, key2id, sub = [], {}, []
    def nid(key, pos):
        if key not in key2id: key2id[key] = len(nodes); nodes.append(pos)
        return key2id[key]
    def edge_key(a, b, s):                     # point at fraction s from a to b, canonical along the edge
        if a > b: a, b, s = b, a, r - s
        if s == 0: return ("v", a)
        if s == r: return ("v", b)
        return ("e", a, b, s)
    for fi, f in enumerate(faces):
        P = V[f]
        if len(f) == 4:
            grid = {}
            for i in range(r + 1):
                for j in range(r + 1):
                    u, v = i / r, j / r
                    pos = (1 - u) * (1 - v) * P[0] + u * (1 - v) * P[1] + u * v * P[2] + (1 - u) * v * P[3]
                    if j == 0: k = edge_key(f[0], f[1], i)
                    elif i == r: k = edge_key(f[1], f[2], j)
                    elif j == r: k = edge_key(f[3], f[2], i)
                    elif i == 0: k = edge_key(f[0], f[3], j)
                    else: k = ("f", fi, i, j)
                    grid[i, j] = nid(k, pos)
            for i in range(r):
                for j in range(r):
                    sub.append((fi, [grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]]))
        else:
            grid = {}
            for i in range(r + 1):
                for j in range(r + 1 - i):
                    k3 = r - i - j
                    pos = (k3 * P[0] + i * P[1] + j * P[2]) / r
                    if j == 0: k = edge_key(f[0], f[1], i)
                    elif i == 0: k = edge_key(f[0], f[2], j)
                    elif k3 == 0: k = edge_key(f[1], f[2], j)
                    else: k = ("f", fi, i, j)
                    grid[i, j] = nid(k, pos)
            for i in range(r):
                for j in range(r - i):
                    sub.append((fi, [grid[i, j], grid[i + 1, j], grid[i, j + 1]]))
                    if i + j < r - 1: sub.append((fi, [grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]]))
    flags = {}
    for name in ("fixed", "pinned", "roller"):
        s = set(rec[name]); ids = set()
        for k, n in key2id.items():
            if k[0] == "v" and k[1] in s: ids.add(n)
            if k[0] == "e" and k[1] in s and k[2] in s: ids.add(n)
        flags[name] = ids
    corner = {k[1]: n for k, n in key2id.items() if k[0] == "v"}
    return np.array(nodes), sub, flags, corner


def solve(rec, r, case):
    nodes, sub, flags, corner = refine(rec, r)
    V = np.array(rec["V"]); faces = rec["faces"]; t = rec["t"]; perf = rec["perf"]
    gdir = np.array(rec["gdir"])
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    for i, p in enumerate(nodes): ops.node(i + 1, *map(float, p))
    for i in flags["fixed"]: ops.fix(i + 1, 1, 1, 1, 1, 1, 1)
    for i in flags["pinned"] - flags["fixed"]: ops.fix(i + 1, 1, 1, 1, 0, 0, 0)
    for i in flags["roller"] - flags["fixed"] - flags["pinned"]:
        f = [1, 1, 1, 0, 0, 0]; f[rec["roller_axis"]] = 0; ops.fix(i + 1, *f)
    Eeff = rec["E"] * (1 - perf); secs = {}
    for tk in sorted(set(round(x, 6) for x in t)):
        secs[tk] = len(secs) + 1
        ops.section("ElasticMembranePlateSection", secs[tk], Eeff, rec["nu"], tk, 0.0)
    # face loads (total vector per face) + self-weight, spread by area over the face's sub-elements
    Fface = np.zeros((len(faces), 3))
    for fi, vec in rec["face_loads"][case]: Fface[fi] += vec
    if case == "D":
        for fi, f in enumerate(faces):
            Fface[fi] += face_area(V[f]) * t[fi] * rec["rho"] * (1 - perf) * GRAV * gdir
    area_f = np.array([face_area(V[f]) for f in faces])
    F = np.zeros((len(nodes), 3)); eles = []
    for e, (fi, nn) in enumerate(sub):
        a = face_area(nodes[nn]); share = Fface[fi] * a / area_f[fi]
        for n in nn: F[n] += share / len(nn)
        tag = e + 1
        ops.element("ShellMITC4" if len(nn) == 4 else "ASDShellT3", tag, *[n + 1 for n in nn], secs[round(t[fi], 6)])
        eles.append((tag, fi, t[fi], len(nn)))
    if case == "L":
        for p, v in enumerate(rec["Fc_L"]):
            if np.any(v): F[corner[p]] += v
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for i in range(len(nodes)):
        if np.any(F[i]): ops.load(i + 1, *F[i], 0.0, 0.0, 0.0)
    ops.system("UmfPack"); ops.numberer("RCM"); ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    assert ops.analyze(1) == 0, "OpenSees shell analysis failed"
    ops.reactions()
    n0 = len(V)
    U = np.array([ops.nodeDisp(corner[p] + 1)[:3] for p in range(n0)])
    sup = flags["fixed"] | flags["pinned"] | flags["roller"]
    R = np.array([ops.nodeReaction(i + 1)[:3] for i in sup]).sum(0) if sup else np.zeros(3)
    # surface von Mises per element (max over Gauss points, top and bottom), then max per original corner point
    vm_face = np.zeros(len(faces))
    for tag, fi, tk, nn in eles:
        s = np.array(ops.eleResponse(tag, "stresses")).reshape(-1, 8)
        for p11, p22, p12, m11, m22, m12, _, _ in s:
            for sgn in (1, -1):
                sx = p11 / tk + sgn * 6 * m11 / tk ** 2; sy = p22 / tk + sgn * 6 * m22 / tk ** 2; txy = p12 / tk + sgn * 6 * m12 / tk ** 2
                vm_face[fi] = max(vm_face[fi], np.sqrt(sx * sx - sx * sy + sy * sy + 3 * txy * txy))
    vm_node = np.zeros(n0)
    for fi, f in enumerate(faces):
        for p in f: vm_node[p] = max(vm_node[p], vm_face[fi])
    return U, R, vm_node, F.sum(0), len(nodes)


def compare(rec, levels):
    rows = []
    for case, label in (("D", "dead"), ("L", "live"), ("W", "wind")):
        if not rec["face_loads"][case] and case != "D" and not (case == "L" and np.any(rec["Fc_L"])): continue
        Uh = np.array(rec["U"][case]); VMh = np.array(rec["VM"][case])
        dh = np.linalg.norm(Uh, axis=1); ih = int(np.argmax(dh))
        for r in levels:
            Uo, Ro, VMo, Fapp, nn = solve(rec, r, case)
            do = np.linalg.norm(Uo, axis=1)
            # stress compared away from support points, where both meshes give singular peaks
            sup = set(rec["fixed"]) | set(rec["pinned"]) | set(rec["roller"])
            faces = rec["faces"]; near = set()
            for f in faces:
                if any(p in sup for p in f): near.update(f)
            mask = np.array([p not in near for p in range(len(rec["V"]))])
            rows.append(dict(case=label, r=r, nodes=nn, dmax_h=float(dh.max()), dmax_o=float(do.max()),
                             d_at_hmax_o=float(do[ih]), err_dmax=float((dh.max() - do.max()) / do.max()),
                             rms_rel=float(np.sqrt(np.mean((dh - do) ** 2)) / do.max()),
                             Fapp=float(np.linalg.norm(Fapp)), R_o=float(np.linalg.norm(Ro)),
                             vm_h=float(VMh[mask].max()), vm_o=float(VMo[mask].max()),
                             err_vm=float((VMh[mask].max() - VMo[mask].max()) / VMo[mask].max()),
                             vm_dmax_h=float(VMh[ih]), vm_dmax_o=float(VMo[ih]),
                             err_vm_dmax=float((VMh[ih] - VMo[ih]) / VMo[ih]) if VMo[ih] > 0 else None,
                             vm_p90_h=float(np.percentile(VMh[mask], 90)), vm_p90_o=float(np.percentile(VMo[mask], 90)),
                             err_vm_p90=float((np.percentile(VMh[mask], 90) - np.percentile(VMo[mask], 90)) / np.percentile(VMo[mask], 90))))
            print("  ", rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "hardhat_shells.json")
    which = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    levels = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2, 4]
    data = json.load(open(src)); report = {}
    for name, rec in data.items():
        if which and name not in which: continue
        print("==", name, len(rec["faces"]), "faces", flush=True)
        report[name] = compare(rec, levels)
    json.dump(report, open(os.environ.get("SHELL_CMP_OUT", os.path.join(HERE, "shell_comparison_results.json")), "w"), indent=1)
