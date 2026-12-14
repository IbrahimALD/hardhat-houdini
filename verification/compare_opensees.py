"""Rebuild Hardhat example models in OpenSees and compare statics and linear buckling.

Input: hardhat_models.json written by export_models.py (geometry, sections, supports,
the exact load vectors Hardhat applies per load case, and Hardhat's own results).
"""
import json, sys
import numpy as np
import scipy.linalg as sla
import openseespy.opensees as ops

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.join(HERE, "hardhat_models.json")
NSUB_STATIC = 1      # elasticBeamColumn with beamUniform load is exact for linear statics
NSUB_BUCKLE = 8


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def local_axes(e, up):
    if abs(float(e @ up)) > 0.99:
        up = np.array([1.0, 0, 0]) if abs(e[0]) < 0.9 else np.array([0, 0, 1.0])
    z = unit(np.cross(e, up)); y = np.cross(z, e)
    return np.vstack([e, y, z])


def build_frame(rec, nsub, transf):
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    V = np.array(rec["V"]); n = len(V); up = -np.array(rec["gdir"])
    E = rec["E"]; G = E / (2 * (1 + rec["nu"]))
    for i, p in enumerate(V): ops.node(i + 1, *map(float, p))
    for p in rec["fixed"]: ops.fix(p + 1, 1, 1, 1, 1, 1, 1)
    for p in rec["pinned"]: ops.fix(p + 1, 1, 1, 1, 0, 0, 0)
    for p in rec["roller"]:
        f = [1, 1, 1, 0, 0, 0]; f[rec["roller_axis"]] = 0; ops.fix(p + 1, *f)
    # Hardhat puts a negligible rotational spring (1e-9 x largest stiffness) on pinned and roller points,
    # which only removes the free twist of a simply supported beam. Mirror it with zero-length springs.
    soft = [p for p in rec["pinned"] + rec["roller"]]
    if soft:
        kmax = 0.0
        for m in rec["members"]:
            L = np.linalg.norm(V[m["b"]] - V[m["a"]]) / nsub
            kmax = max(kmax, E * m["A"] / L, 12 * E * max(m["Is"], m["Iw"]) / L ** 3, 4 * E * max(m["Is"], m["Iw"]) / L)
        ops.uniaxialMaterial("Elastic", 900, 1e-9 * kmax)
    tag_node, tag_ele, eles = n + 1, 1, []
    for p in soft:
        ops.node(tag_node, *map(float, V[p])); ops.fix(tag_node, 1, 1, 1, 1, 1, 1)
        ops.element("zeroLength", 900000 + p, tag_node, p + 1, "-mat", 900, 900, 900, "-dir", 4, 5, 6)
        tag_node += 1
    for mi, m in enumerate(rec["members"]):
        a, b = V[m["a"]], V[m["b"]]; e = unit(b - a); Rm = local_axes(e, up)
        ops.geomTransf(transf, mi + 1, *Rm[2])
        chain = [m["a"] + 1]
        for s in range(1, nsub):
            ops.node(tag_node, *(a + (b - a) * s / nsub)); chain.append(tag_node); tag_node += 1
        chain.append(m["b"] + 1)
        tags = []
        for s in range(nsub):
            ops.element("elasticBeamColumn", tag_ele, chain[s], chain[s + 1], m["A"], E, G, m["J"], m["Iw"], m["Is"], mi + 1)
            tags.append(tag_ele); tag_ele += 1
        eles.append((tags, Rm))
    return n, eles


def apply_frame_loads(rec, eles, factors):
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    n = len(rec["V"])
    F = sum(f * np.array(rec["F"][k]) for k, f in factors.items())
    for i in range(n):
        if np.any(F[i]): ops.load(i + 1, *F[i], 0.0, 0.0, 0.0)
    for k, f in factors.items():
        for mi, q in rec["q"][k]:
            tags, Rm = eles[mi]; ql = Rm @ (f * np.array(q))
            ops.eleLoad("-ele", *tags, "-type", "-beamUniform", ql[1], ql[2], ql[0])


def build_truss(rec, corot):
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 3)
    V = np.array(rec["V"])
    for i, p in enumerate(V): ops.node(i + 1, *map(float, p))
    for p in rec["fixed"] + rec["pinned"]: ops.fix(p + 1, 1, 1, 1)
    for p in rec["roller"]:
        f = [1, 1, 1]; f[rec["roller_axis"]] = 0; ops.fix(p + 1, *f)
    ops.uniaxialMaterial("Elastic", 1, rec["E"])
    for mi, m in enumerate(rec["members"]):
        ops.element("corotTruss" if corot else "Truss", mi + 1, m["a"] + 1, m["b"] + 1, m["A"], 1)
    return len(V)


def apply_truss_loads(rec, factors):
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    F = sum(f * np.array(rec["F"][k]) for k, f in factors.items())
    for i in range(len(rec["V"])):
        if np.any(F[i]): ops.load(i + 1, *F[i])


def build_truss_pdelta(rec):
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    V = np.array(rec["V"]); E = rec["E"]; G = E / (2 * (1 + rec["nu"]))
    for i, p in enumerate(V): ops.node(i + 1, *map(float, p))
    for p in rec["fixed"] + rec["pinned"]: ops.fix(p + 1, 1, 1, 1, 0, 0, 0)
    for p in rec["roller"]:
        f = [1, 1, 1, 0, 0, 0]; f[rec["roller_axis"]] = 0; ops.fix(p + 1, *f)
    for mi, m in enumerate(rec["members"]):
        e = unit(V[m["b"]] - V[m["a"]]); ref = np.array([0, 1.0, 0]) if abs(e[1]) < 0.9 else np.array([1.0, 0, 0])
        ops.geomTransf("PDelta", mi + 1, *unit(np.cross(e, ref)))
        Ib = m["A"] * 1e-8                                   # negligible bending: behaves as a pin-jointed bar
        ops.element("elasticBeamColumn", mi + 1, m["a"] + 1, m["b"] + 1, m["A"], E, G, Ib, Ib, Ib, mi + 1)


def apply_truss_loads_6(rec, factors):
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    F = sum(f * np.array(rec["F"][k]) for k, f in factors.items())
    for i in range(len(rec["V"])):
        if np.any(F[i]): ops.load(i + 1, *F[i], 0.0, 0.0, 0.0)


def solve_static():
    ops.system("UmfPack"); ops.numberer("RCM"); ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    assert ops.analyze(1) == 0, "OpenSees static analysis failed"
    ops.reactions()


def tangent():
    """Assemble the current tangent (constrained DOFs eliminated) as a dense matrix."""
    neq = ops.systemSize()
    return np.array(ops.printA("-ret")).reshape(neq, neq)


def buckling_factor(build, load):
    """alpha_cr from K0 and the tangent under the reference load: (K0 - lambda*G) singular, G = K0 - K1."""
    build(); load()
    ops.system("FullGeneral"); ops.numberer("Plain"); ops.constraints("Transformation")
    ops.integrator("LoadControl", 0.0); ops.algorithm("Linear"); ops.analysis("Static")
    ops.analyze(1); K0 = tangent()                    # zero load: elastic stiffness
    ops.integrator("LoadControl", 1.0); ops.analyze(1)  # first-order forces under the reference load
    ops.integrator("LoadControl", 0.0); ops.analyze(1); K1 = tangent()
    G = K0 - K1
    K0 = 0.5 * (K0 + K0.T); G = 0.5 * (G + G.T)
    keep = np.abs(np.diag(K0)) > 1e-6 * np.abs(np.diag(K0)).max()     # drop bar-rotation DOFs with ~zero stiffness
    if not keep.all():
        # condense them out statically so the translational problem is exact
        a, b = keep, ~keep
        Kbb = K0[np.ix_(b, b)] + np.eye(b.sum()) * 1e-12 * np.abs(np.diag(K0)).max()
        K0 = K0[np.ix_(a, a)] - K0[np.ix_(a, b)] @ np.linalg.solve(Kbb, K0[np.ix_(b, a)])
        G = G[np.ix_(a, a)]
    d = 1.0 / np.sqrt(np.abs(np.diag(K0)))             # symmetric diagonal scaling: K0 mixes N/m and N*m/rad terms
    K0 = K0 * d[:, None] * d[None, :]; G = G * d[:, None] * d[None, :]
    K0 += np.eye(len(K0)) * 1e-12
    mu = sla.eigh(G, K0, eigvals_only=True).max()
    return 1.0 / mu if mu > 1e-12 else float("inf")


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def compare(rec):
    kind, n = rec["kind"], len(rec["V"])
    rows = []
    for k, label in (("D", "dead"), ("L", "live"), ("W", "wind")):
        Fk = np.array(rec["F"][k]); qk = rec["q"][k]
        if not np.any(Fk) and not qk: continue
        hh = rec["res"][k]; Uh = np.array(hh["U"]); Rh = np.array(hh["R"])
        if kind == "frame":
            _, eles = build_frame(rec, NSUB_STATIC, "Linear"); apply_frame_loads(rec, eles, {k: 1.0})
        else:
            build_truss(rec, False); apply_truss_loads(rec, {k: 1.0})
        solve_static()
        Uo = np.array([ops.nodeDisp(i + 1)[:3] for i in range(n)])
        sup = sorted(set(rec["fixed"]) | set(rec["pinned"]) | set(rec["roller"]))
        Ro = np.array([ops.nodeReaction(i + 1)[:3] for i in range(n)])
        dmax_h = np.linalg.norm(Uh, axis=1).max(); dmax_o = np.linalg.norm(Uo, axis=1).max()
        err_u = np.abs(Uh - Uo).max() / max(dmax_o, 1e-15)
        Rs_h = Rh[sup].sum(0); Rs_o = Ro[sup].sum(0)
        err_r = np.abs(Rh[sup] - Ro[sup]).max() / max(np.abs(Ro[sup]).max(), 1e-9)
        row = dict(case=label, dmax_h=dmax_h, dmax_o=dmax_o, err_u=err_u, Rsum_h=np.linalg.norm(Rs_h),
                   Rsum_o=np.linalg.norm(Rs_o), err_r=err_r)
        if kind == "frame":
            # axial force and end moments of every member (local end forces, both ends)
            Eh, Eo = [], []
            for mi, (tags, Rm) in enumerate(eles):
                fo = np.array(ops.eleResponse(tags[0], "localForce"))
                fh0, fh1 = np.array(hh["Eend"][mi][0]), np.array(hh["Eend"][mi][1])
                Eh.append(np.r_[fh0, fh1]); Eo.append(fo)
            Eh, Eo = np.array(Eh), np.array(Eo)
            N_h, N_o = Eh[:, 6], Eo[:, 6]
            Mh = np.abs(Eh[:, [4, 5, 10, 11]]).max(1); Mo = np.abs(Eo[:, [4, 5, 10, 11]]).max(1)
            row.update(Nmax_h=np.abs(N_h).max(), Nmax_o=np.abs(N_o).max(),
                       err_N=np.abs(N_h - N_o).max() / max(np.abs(N_o).max(), 1e-9),
                       Mmax_h=Mh.max(), Mmax_o=Mo.max(), err_M=np.abs(Mh - Mo).max() / max(Mo.max(), 1e-9))
        else:
            N_h = np.array(hh["N"]); N_o = np.array([ops.basicForce(mi + 1)[0] for mi in range(len(rec["members"]))])
            row.update(Nmax_h=np.abs(N_h).max(), Nmax_o=np.abs(N_o).max(),
                       err_N=np.abs(N_h - N_o).max() / max(np.abs(N_o).max(), 1e-9))
        rows.append(row)
    alphas = []
    for (tag, t), (_, a_h) in zip(rec["combos"], rec["alpha"]):
        fac = {"D": t[0], "L": t[1], "W": t[2]}
        if a_h is None or a_h == float("inf") or (isinstance(a_h, float) and np.isinf(a_h)):
            alphas.append(dict(combo=tag, a_h=a_h, a_o=None)); continue
        if kind == "frame":
            holder = {}
            def b(): holder["e"] = build_frame(rec, NSUB_BUCKLE, "PDelta")[1]
            def l(): apply_frame_loads(rec, holder["e"], fac)
        else:
            # bars as PDelta beam elements with negligible bending stiffness: pure geometric stiffness N/L,
            # no spurious member-rotation terms (corotTruss tangents mix those in)
            def b(): build_truss_pdelta(rec)
            def l(): apply_truss_loads_6(rec, fac)
        a_o = buckling_factor(b, l)
        alphas.append(dict(combo=tag, a_h=a_h, a_o=a_o))
    return rows, alphas


if __name__ == "__main__":
    data = json.load(open(SRC))
    report = {}
    for name, rec in data.items():
        rows, alphas = compare(rec)
        report[name] = dict(kind=rec["kind"], members=len(rec["members"]), nodes=len(rec["V"]), static=rows, buckling=alphas)
        print("\n==", name, rec["kind"], len(rec["members"]), "members")
        for r in rows: print("  ", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
        for a in alphas: print("   alpha", a)
    json.dump(report, open(__import__("os").path.join(HERE, "comparison_results.json"), "w"), indent=1, default=float)
