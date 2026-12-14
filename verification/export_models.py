"""Export Hardhat example models, loads and Hardhat results to JSON (run with hython)."""
import json, os, sys, tempfile
import numpy as np
import hou

# Run from the repository root:  hython verification/export_models.py
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP = os.path.join(ROOT, "examples", "Hardhat_Examples.hip").replace("\\", "/")
LIB = os.path.join(ROOT, "otls", "hardhat.hda").replace("\\", "/")
OUT = os.path.join(ROOT, "verification", "hardhat_models.json")
CASES = [("/obj/ex04_frame_two_storey_building/Hardhat", "frame"),
         ("/obj/ex03_beam_simple_span/Hardhat", "frame"),
         ("/obj/ex02_truss_warren_bridge/Hardhat", "truss"),
         ("/obj/ex01_truss_lattice_tower/Hardhat", "truss")]

hou.hipFile.load(HIP, suppress_save_prompt=True, ignore_load_warnings=True)
hou.hda.installFile(LIB)
for d in hou.nodeType(hou.sopNodeTypeCategory(), "ia::structural_analyzer::1.0").allInstalledDefinitions():
    if os.path.normcase(os.path.abspath(d.libraryFilePath())) == os.path.normcase(os.path.abspath(LIB)): d.setIsPreferred(True)

out = {}
for path, kind in CASES:
    node = hou.node(path); hm = node.hdaModule()
    geo = node.inputs()[0].geometry().freeze()
    c = hm.read_context(node, geo); c.objs = hm.load_objects(c); hm.wind_setup(c)
    c.Rsup = None; c.alpha = []; c.alpha_min = None; c.amp = 1.0; c.stab_fail = False
    M = hm.read_members(c)
    F6, qline = hm.member_loads(c, M)
    midx = {id(m): i for i, m in enumerate(M)}
    hasL = bool(np.any(F6["L"])) or bool(qline["L"]); hasW = c.wind_total > 0
    combos = hm.stability_combos(c, hasL, hasW)
    rec = dict(kind=kind, name=path.split("/")[2], V=c.V.tolist(), fixed=list(c.fixed), pinned=list(c.pinned),
               roller=list(c.roller), roller_axis=int(c.roller_axis), gdir=list(map(float, c.gdir)),
               E=float(c.mat["E"]), nu=float(c.mat["nu"]), combos=[[tag, list(map(float, t))] for tag, t in combos],
               members=[dict(a=int(m["a"]), b=int(m["b"]), A=float(m["sp"]["A"]), Is=float(m["sp"]["Is"]),
                             Iw=float(m["sp"]["Iw"]), J=float(m["sp"]["J"]), sec=m["sec"]) for m in M])
    if kind == "frame":
        nseg = max(int(hm._ev(node, "beam_segments", 4)), 1)
        FB = hm.frame_build(c, M, nseg)
        res, Ek = {}, {}
        for k in "DLW":
            U, R, E, Fapp = hm.frame_case(c, FB, M, F6[k], qline[k]); Ek[k] = E
            Eb = E.reshape(len(M), nseg, 12)
            res[k] = dict(U=U.tolist(), R=R.tolist(),
                          Eend=[[Eb[i, 0, :6].tolist(), Eb[i, -1, 6:].tolist()] for i in range(len(M))])
        rec["alpha"] = [[tag, hm.frame_alpha(FB, t[0] * Ek["D"] + t[1] * Ek["L"] + t[2] * Ek["W"])] for tag, t in combos]
        rec["F"] = {k: F6[k][:, :3].tolist() for k in "DLW"}
        rec["q"] = {k: [[midx[id(m)], list(map(float, qv))] for m, qv in qline[k]] for k in "DLW"}
        rec["nseg"] = nseg
    else:
        for k in "DLW": hm.lump_line_loads(F6[k], qline[k])
        rec["F"] = {k: F6[k][:, :3].tolist() for k in "DLW"}; rec["q"] = {k: [] for k in "DLW"}
        ccx = hm.find_ccx(hm._ev(node, "ccx_path", ""))
        secs = {}
        for m in M: secs.setdefault(m["sec"], []).append(m)
        blocks, sblocks, eid = [], [], 1
        for si, (sname, ms) in enumerate(secs.items()):
            s = "*ELEMENT, TYPE=T3D2, ELSET=E%d\n" % si
            for m in ms: s += "%d, %d, %d\n" % (eid, m["a"] + 1, m["b"] + 1); eid += 1
            blocks.append(s); sblocks.append("*SOLID SECTION, ELSET=E%d, MATERIAL=MAT\n%.6E\n" % (si, ms[0]["sp"]["A"]))
        wd = tempfile.mkdtemp(prefix="hh_verify_")
        res, Nk = {}, {}
        for k in "DLW":
            if not np.any(F6[k]):
                res[k] = dict(U=np.zeros((c.n, 3)).tolist(), R=np.zeros((c.n, 3)).tolist(), N=[0.0] * len(M)); Nk[k] = np.zeros(len(M)); continue
            d = os.path.join(wd, k); os.makedirs(d, exist_ok=True)
            inp = os.path.join(d, "job.inp"); hm.write_job(inp, c, blocks, sblocks, F6[k][:, :3])
            U, _, RF = hm.parse_frd(hm.run_ccx(inp, ccx), c.n)
            R = RF - F6[k][:, :3]
            N = np.array([m["sp"]["A"] * c.mat["E"] / m["L"] * float((U[m["b"]] - U[m["a"]]) @ m["e"]) for m in M]); Nk[k] = N
            res[k] = dict(U=U.tolist(), R=R.tolist(), N=N.tolist())
        rec["alpha"] = [[tag, hm.truss_alpha(c, M, t[0] * Nk["D"] + t[1] * Nk["L"] + t[2] * Nk["W"])] for tag, t in combos]
    rec["res"] = res
    out[rec["name"]] = rec
    print("exported", rec["name"], len(M), "members", c.n, "nodes", rec["alpha"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"))
print("done")
