"""Export Hardhat SHELL models, their exact loads and Hardhat's per-case results to JSON (run with hython).

The engine module is loaded from the repository source (identical to the asset's Python module) so its
internal steps can be observed: face loads as Hardhat builds them, and per-load-case displacements and
stresses before they are combined.
"""
import importlib.util, json, os, sys, tempfile
import numpy as np
import hou

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.environ.get("HARDHAT_ENGINE", os.path.join(ROOT, "src", "hardhat_engine.py"))
LIB = os.environ.get("HARDHAT_HDA", os.path.join(ROOT, "otls", "hardhat.hda"))
OUT = os.environ.get("HARDHAT_SHELL_OUT", os.path.join(ROOT, "verification", "hardhat_shells.json"))
MODELS = json.loads(os.environ["HARDHAT_SHELL_MODELS"]) if "HARDHAT_SHELL_MODELS" in os.environ else [
    [os.path.join(ROOT, "examples", "Hardhat_Examples.hip"), "/obj/ex05_shell_steel_plate/Hardhat", "steel_plate"],
    [os.path.join(ROOT, "examples", "Hardhat_Examples.hip"), "/obj/ex06_shell_vault_roof/Hardhat", "vault_roof"]]

spec = importlib.util.spec_from_file_location("hardhat_engine", ENGINE)
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)

out = {}
current = None
for hip, path, label in MODELS:
    if hip != current:
        hou.hipFile.load(hip.replace("\\", "/"), suppress_save_prompt=True, ignore_load_warnings=True)
        hou.hda.installFile(LIB.replace("\\", "/"))
        nt = hou.nodeType(hou.sopNodeTypeCategory(), "ia::structural_analyzer::1.0")
        for d in nt.allInstalledDefinitions():
            if os.path.normcase(os.path.abspath(d.libraryFilePath())) == os.path.normcase(os.path.abspath(LIB)): d.setIsPreferred(True)
        current = hip
    node = hou.node(path)
    geo = node.inputs()[0].geometry().freeze()
    if label.endswith("_uniform") and geo.findPrimAttrib("thickness_mm") is not None:
        geo.findPrimAttrib("thickness_mm").destroy()
    c = H.read_context(node, geo); c.objs = H.load_objects(c); H.wind_setup(c)
    c.Rsup = None; c.alpha = []; c.alpha_min = None; c.amp = 1.0; c.stab_fail = False
    c.stab_check = False                      # statics only for this comparison
    rec = dict(label=label, V=c.V.tolist(), fixed=list(c.fixed), pinned=list(c.pinned), roller=list(c.roller),
               roller_axis=int(c.roller_axis), gdir=list(map(float, c.gdir)), E=float(c.mat["E"]), nu=float(c.mat["nu"]),
               rho=float(c.mat["rho"]), perf=float(H._ev(node, "perforation_pct", 0.0)) / 100.0,
               t_default=float(H._ev(node, "thickness_mm", 10.0)) / 1000.0)
    has_t = geo.findPrimAttrib("thickness_mm") is not None
    faces, tf = [], []
    for pr in geo.prims():
        f = [v.point().number() for v in pr.vertices()]
        if len(f) < 3: continue
        tp = rec["t_default"]
        if has_t:
            tv = float(pr.attribValue("thickness_mm"))
            if tv > 0: tp = tv / 1000.0
        if len(f) <= 4: faces.append(f); tf.append(tp)
        else:
            for k in range(1, len(f) - 1): faces.append([f[0], f[k], f[k + 1]]); tf.append(tp)
    rec["faces"], rec["t"] = faces, tf
    fidx = {tuple(f): k for k, f in enumerate(faces)}
    face_loads = {k: [] for k in "DLW"}
    orig_sl, orig_cc = H.surface_loads, H.combine_continuum
    def sl(c_, faces_, open_surface, add):
        def add2(case, f, vec):
            face_loads[case].append([fidx[tuple(f)], list(map(float, vec))]); add(case, f, vec)
        return orig_sl(c_, faces_, open_surface, add2)
    cap = {}
    def cc(c_, U, S):
        cap["U"] = {k: np.array(U[k]).tolist() for k in "DLW"}
        cap["VM"] = {}
        for k in "DLW":
            vm = np.zeros(c_.n)
            for i, L in enumerate(S[k]):
                if L: vm[i] = float(H._principal(np.array(L, float))[0].max())
            cap["VM"][k] = vm.tolist()
        return orig_cc(c_, U, S)
    H.surface_loads, H.combine_continuum = sl, cc
    Fc = np.zeros((c.n, 6))
    try:
        cand = c.load_pts if c.load_pts else sorted({i for f in faces for i in f})
        if c.objs: H.apply_load_objects(c, Fc, cand)
        H.apply_force_attrib(c, Fc)
        c2 = H.read_context(node, geo); c2.objs = H.load_objects(c2); H.wind_setup(c2)
        c2.Rsup = None; c2.alpha = []; c2.alpha_min = None; c2.amp = 1.0; c2.stab_fail = False; c2.stab_check = False
        ccx = H.find_ccx(H._ev(node, "ccx_path", ""))
        wd = tempfile.mkdtemp(prefix="hh_shell_")
        H.analyse_shell(c2, wd, ccx)
    finally:
        H.surface_loads, H.combine_continuum = orig_sl, orig_cc
    rec["face_loads"] = face_loads
    rec["Fc_L"] = Fc[:, :3].tolist()
    rec["U"], rec["VM"] = cap["U"], cap["VM"]
    out[label] = rec
    print("exported", label, len(faces), "faces", c.n, "points", {k: len(v) for k, v in face_loads.items()})

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"))
print("done")
