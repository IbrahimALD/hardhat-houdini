"""
HARDHAT v2.0.6  -  structural analyzer for Houdini (structural_analyzer.py)
Author: Ibrahim Alrashed  |  engine: CalculiX + built-in 3D frame solver

Types  : 0 TRUSS (CalculiX T3D2) | 1 BEAM/FRAME (built-in 12-dof frame solver)
         2 SHELL (CalculiX S8R/S6) | 3 SOLID (CalculiX C3D10)
Cases  : D dead (self-weight + extra dead), L live (area load, load objects, 'force'), W wind.
ULS    : EN 1990 eq. 6.10 - envelope of every combination: live leading, wind leading,
         wind in both directions, dead favourable (1.0).
SLS    : characteristic combinations - sag under live load, sway under wind-leading.
Wind   : EN 1991-1-4 peak velocity pressure qp(z) (terrain category + height) or basic 1/2 rho v^2.
Members: tension, flexural buckling (curve c), lateral-torsional buckling (I-sections, timber
         rectangles), shear, linear N+M interaction (conservative).
Stability: frames - elastic critical factor alpha_cr from geometric stiffness (EN 1993 5.2.1),
         trusses/shells - CalculiX *BUCKLE; shells use an imperfection knockdown.
Linear-elastic static analysis for design-stage checking. Not a certified design.
"""
import os, math, datetime
import numpy as np

# SciPy is optional. Houdini ships NumPy but not SciPy, so every SciPy call below has a
# NumPy-only fallback: dense matrices for the frame/truss solvers, union-find for connectivity
# and a uniform grid for nearest-point searches. With SciPy installed, the sparse paths are used.
try:
    import scipy.sparse, scipy.sparse.linalg, scipy.sparse.csgraph, scipy.spatial, scipy.linalg   # noqa: F401
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False
DENSE_LIMIT = 6000          # largest frame/truss system (free DOFs) solved densely without SciPy
BIG_NO_SCIPY = ("This model has %d unknowns, too many to solve without SciPy (limit %d).\n"
                "Reduce 'beam_segments' or the number of members, or install SciPy into Houdini's Python.")


def _assemble(rows, cols, vals, n):
    """Square matrix from (row, col, value) triplets, duplicates summed: sparse CSR or dense array."""
    rows = np.concatenate(rows) if isinstance(rows, list) else np.asarray(rows)
    cols = np.concatenate(cols) if isinstance(cols, list) else np.asarray(cols)
    vals = np.concatenate(vals) if isinstance(vals, list) else np.asarray(vals, dtype=float)
    if HAVE_SCIPY:
        return scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    if n > DENSE_LIMIT: raise RuntimeError(BIG_NO_SCIPY % (n, DENSE_LIMIT))
    flat = rows.astype(np.int64) * n + cols.astype(np.int64)
    return np.bincount(flat, weights=vals, minlength=n * n).reshape(n, n)


def _diag(K):
    return np.asarray(K.diagonal()).ravel().copy()


def _add_diag(K, d):
    if HAVE_SCIPY: return (K + scipy.sparse.diags(d)).tocsr()
    K = K.copy(); K[np.diag_indices(K.shape[0])] += d; return K


def _sub(K, idx):
    if HAVE_SCIPY: return K[idx][:, idx]
    return K[np.ix_(idx, idx)]


class _DenseSPD(object):
    """Cholesky factor of a symmetric positive definite matrix (NumPy-only stand-in for splu)."""
    def __init__(self, A):
        n = A.shape[0]
        try:
            L = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            raise RuntimeError("singular")
        dg = np.diag(L) ** 2
        if n and dg.min() < 1e-13 * dg.max(): raise RuntimeError("singular")
        self.Linv = np.linalg.solve(L, np.eye(n))

    def solve(self, b):
        return self.Linv.T @ (self.Linv @ np.asarray(b, dtype=float))


def _factor(Kff):
    """Factorise the free-free stiffness matrix; RuntimeError if it is singular."""
    if HAVE_SCIPY:   # symmetric ordering + no pivoting: same result, far less fill-in on large models
        return scipy.sparse.linalg.splu(Kff.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                        options=dict(SymmetricMode=True))
    return _DenseSPD(Kff)


# ---- progress / interrupt (Houdini's Esc dialog on long solves)
_OP = None
LAST_WARN = []

def _stage(msg, frac=None):
    """Report progress on long analyses; raises hou.OperationInterrupted if the user presses Esc."""
    if _OP is None: return
    try:
        _OP.updateLongProgress(frac if frac is not None else -1.0, msg)
    except Exception as e:
        if e.__class__.__name__ == "OperationInterrupted": raise



def _components(n, rows, cols):
    """Connected components of an undirected graph (n nodes, edge lists): (count, label per node)."""
    if HAVE_SCIPY:
        G = scipy.sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        return scipy.sparse.csgraph.connected_components(G, directed=False)
    parent = list(range(n))

    def find(i):
        root = i
        while parent[root] != root: root = parent[root]
        while parent[i] != root: parent[i], i = root, parent[i]
        return root
    for a, b in zip(rows, cols):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    lab = np.array([find(i) for i in range(n)], dtype=np.int64)
    if n == 0: return 0, lab
    _, lab = np.unique(lab, return_inverse=True)
    return int(lab.max()) + 1, lab


class _Grid(object):
    """Uniform-grid point index: nearest-point queries and close-pair counts without SciPy."""
    def __init__(self, P, h=None):
        P = np.asarray(P, dtype=float)
        if P.ndim == 2 and P.shape[1] == 2: P = np.c_[P, np.zeros(len(P))]
        self.P = P
        if h is None:
            ext = float(np.ptp(P, axis=0).max()) if len(P) else 1.0
            h = 1.5 * ext / max(math.sqrt(len(P)), 1.0)
        self.h = max(float(h), 1e-12)
        self.cells = {}
        for i, k in enumerate(np.floor(P / self.h).astype(np.int64).tolist()):
            self.cells.setdefault(tuple(k), []).append(i)
        self.kmin = np.floor(P.min(0) / self.h).astype(np.int64) if len(P) else np.zeros(3, np.int64)
        self.kmax = np.floor(P.max(0) / self.h).astype(np.int64) if len(P) else np.zeros(3, np.int64)

    def _ring(self, c, r):
        if r == 0:
            yield c; return
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    if max(abs(dx), abs(dy), abs(dz)) == r: yield (c[0] + dx, c[1] + dy, c[2] + dz)

    def query(self, Q):
        """(distance, index) of the nearest stored point for every query point."""
        Q = np.asarray(Q, dtype=float)
        if Q.ndim == 2 and Q.shape[1] == 2: Q = np.c_[Q, np.zeros(len(Q))]
        dist = np.empty(len(Q)); near = np.empty(len(Q), dtype=np.int64)
        for qi, q in enumerate(Q):
            ca = np.floor(q / self.h).astype(np.int64); c = tuple(int(v) for v in ca)
            rlim = int(max(np.max(np.abs(ca - self.kmin)), np.max(np.abs(self.kmax - ca)))) + 1
            best_d, best_i, r = np.inf, -1, 0
            while r <= rlim:
                for cell in self._ring(c, r):
                    ids = self.cells.get(cell)
                    if not ids: continue
                    d = np.sqrt(((self.P[ids] - q) ** 2).sum(1)); j = int(np.argmin(d))
                    if d[j] < best_d: best_d, best_i = float(d[j]), ids[j]
                if best_i >= 0 and best_d <= r * self.h: break
                r += 1
            dist[qi], near[qi] = best_d, best_i
        return dist, near

    def count_pairs(self, tol):
        """Number of point pairs closer than tol (grid cell size must be >= tol)."""
        n = 0
        for i, p in enumerate(self.P):
            c = tuple(int(v) for v in np.floor(p / self.h).astype(np.int64))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        ids = self.cells.get((c[0] + dx, c[1] + dy, c[2] + dz))
                        if not ids: continue
                        ids = [j for j in ids if j > i]
                        if ids: n += int(np.sum(np.sqrt(((self.P[ids] - p) ** 2).sum(1)) <= tol))
        return n


def _nearest(P, Q):
    """(distance, index into P) of the nearest point of P for every point of Q."""
    if HAVE_SCIPY: return scipy.spatial.cKDTree(P).query(Q)
    P = np.asarray(P, dtype=float); Q = np.asarray(Q, dtype=float)
    if len(P) * len(Q) > 2e8: return _Grid(P).query(Q)
    dist = np.empty(len(Q)); near = np.empty(len(Q), dtype=np.int64)
    step = max(1, int(5e6 // max(len(P), 1)))
    pp = (P ** 2).sum(1)
    for s in range(0, len(Q), step):
        q = Q[s:s + step]
        d2 = (q ** 2).sum(1)[:, None] - 2.0 * (q @ P.T) + pp[None, :]
        j = np.argmin(d2, axis=1)
        near[s:s + step] = j; dist[s:s + step] = np.sqrt(((q - P[j]) ** 2).sum(1))
    return dist, near


def _count_close_pairs(P, tol):
    if HAVE_SCIPY: return len(scipy.spatial.cKDTree(P).query_pairs(tol))
    return _Grid(P, h=tol).count_pairs(tol)

VERSION = "2.0.6"
CCX_DEFAULT = r"C:/Program Files (x86)/bConverged/CalculiX/bin/ccx.bat"
GRAV = 9.81
RHO_AIR = 1.25
TYPE_NAMES = ["TRUSS", "BEAM / FRAME", "SHELL", "SOLID"]
UNIT_SCALE = [1.0, 0.01, 0.001, 0.3048, 0.0254]
UNIT_NAMES = ["m", "cm", "mm", "ft", "in"]
TERRAIN = [(0.003, 1.0), (0.01, 1.0), (0.05, 2.0), (0.3, 5.0), (1.0, 10.0)]      # (z0, zmin) EN 1991-1-4 Table 4.1
TERRAIN_NAMES = ["0 sea/coast", "I lakes/flat", "II open country", "III suburban/forest", "IV city"]
NOT_COVERED = ("connections, fatigue, vibration/dynamics, seismic, fire, foundations, reinforcement design, "
               "torsion, local buckling of custom thin-walled sections, load patterning")

MATERIALS = {
    "steel_s355":   dict(label="Steel S355",      E=210e9, nu=0.30, rho=7850.0, kind="steel",    fy=355e6),
    "steel_s275":   dict(label="Steel S275",      E=210e9, nu=0.30, rho=7850.0, kind="steel",    fy=275e6),
    "concrete_c30": dict(label="Concrete C30/37", E=33e9,  nu=0.20, rho=2500.0, kind="concrete", fck=30e6, fctm=2.9e6),
    "timber_gl24":  dict(label="Timber GL24h",    E=11.5e9, nu=0.30, rho=420.0, kind="timber",   fy=24e6, fv=3.5e6, E05=9.6e9),
}

# SI units. Is/Iw strong/weak second moment, J torsion, Ws/Ww elastic moduli, is_/iw radii,
# Avs/Avw shear areas for shear in the strong / weak bending plane.
SECTIONS = {
    "HEB600": dict(kind="I", A=270.0e-4, Is=171000e-8, Iw=13530e-8, J=669e-8,  h=0.600, b=0.300, tf=0.030, tw=0.0155,
                   Ws=5701e-6, Ww=902e-6, is_=0.2517, iw=0.0708, Avs=110.8e-4, Avw=180.0e-4),
    "HEB400": dict(kind="I", A=197.8e-4, Is=57680e-8,  Iw=10820e-8, J=356e-8,  h=0.400, b=0.300, tf=0.024, tw=0.0135,
                   Ws=2884e-6, Ww=721e-6, is_=0.1708, iw=0.0740, Avs=69.98e-4, Avw=144.0e-4),
    "HEB300": dict(kind="I", A=149.1e-4, Is=25170e-8,  Iw=8563e-8,  J=185e-8,  h=0.300, b=0.300, tf=0.019, tw=0.011,
                   Ws=1678e-6, Ww=571e-6, is_=0.1299, iw=0.0758, Avs=47.43e-4, Avw=114.0e-4),
    "HEB200": dict(kind="I", A=78.1e-4,  Is=5696e-8,   Iw=2003e-8,  J=59.3e-8, h=0.200, b=0.200, tf=0.015, tw=0.009,
                   Ws=570e-6, Ww=200e-6, is_=0.0854, iw=0.0507, Avs=24.83e-4, Avw=60.0e-4),
    "IPE500": dict(kind="I", A=116.0e-4, Is=48200e-8,  Iw=2142e-8,  J=89.3e-8, h=0.500, b=0.200, tf=0.016, tw=0.0102,
                   Ws=1928e-6, Ww=214e-6, is_=0.2040, iw=0.0431, Avs=59.87e-4, Avw=64.0e-4),
    "IPE300": dict(kind="I", A=53.8e-4,  Is=8356e-8,   Iw=604e-8,   J=20.1e-8, h=0.300, b=0.150, tf=0.0107, tw=0.0071,
                   Ws=557e-6, Ww=80.5e-6, is_=0.1246, iw=0.0335, Avs=25.68e-4, Avw=32.1e-4),
    "CHS219": dict(kind="tube", A=53.1e-4, Is=2960e-8, Iw=2960e-8, J=5920e-8, h=0.219, b=0.219,
                   Ws=270e-6, Ww=270e-6, is_=0.0747, iw=0.0747, Avs=33.8e-4, Avw=33.8e-4),
}

def rect_section(b, h):
    A = b * h; Is = b * h ** 3 / 12; Iw = h * b ** 3 / 12
    a, c = max(b, h), min(b, h)
    J = a * c ** 3 * (1 / 3.0 - 0.21 * c / a * (1 - c ** 4 / (12 * a ** 4)))
    return dict(kind="rect", A=A, Is=Is, Iw=Iw, J=J, h=h, b=b, Ws=b * h * h / 6, Ww=h * b * b / 6,
                is_=math.sqrt(Is / A), iw=math.sqrt(Iw / A), Avs=A / 1.5, Avw=A / 1.5)

def circ_section(d):
    A = math.pi * d * d / 4; I = math.pi * d ** 4 / 64
    return dict(kind="circ", A=A, Is=I, Iw=I, J=2 * I, h=d, b=d, Ws=I / (d / 2), Ww=I / (d / 2), is_=d / 4, iw=d / 4,
                Avs=0.75 * A, Avw=0.75 * A)

# ----------------------------------------------------------------------------------------------
def _ev(node, name, default=None):
    p = node.parm(name)
    if p is None:
        t = node.parmTuple(name)
        return tuple(t.eval()) if t is not None else default
    return p.eval()

def _unit(v):
    v = np.asarray(v, dtype=float); n = np.linalg.norm(v)
    return v / n if n > 0 else v

def _chi(lam_bar, alpha=0.49):
    if lam_bar <= 0.2: return 1.0
    phi = 0.5 * (1 + alpha * (lam_bar - 0.2) + lam_bar ** 2)
    return min(1.0, 1.0 / (phi + math.sqrt(max(phi ** 2 - lam_bar ** 2, 0.0))))

def _color(u):
    if u > 1.0: return (1.0, 0.0, 1.0)            # magenta = fails
    u = max(u, 0.0)
    if u < 0.5: return (0.0, u * 2, 1.0 - u * 2)   # blue -> green
    if u < 0.8: return ((u - 0.5) / 0.3, 1.0, 0.0) # green -> yellow
    return (1.0, max(0.0, 1.0 - (u - 0.8) / 0.2), 0.0)

class Ctx(object):
    pass

def read_context(node, geo):
    c = Ctx()
    c.node, c.geo = node, geo
    c.warn = []
    c.info = []
    c.type = int(_ev(node, "analysis_type", 0))
    mk = _ev(node, "material", "steel_s355")
    if mk == "custom":
        c.mat = dict(label="Custom", E=_ev(node, "c_E", 210.0) * 1e9, nu=_ev(node, "c_nu", 0.3), rho=_ev(node, "c_rho", 7850.0),
                     kind="steel", fy=_ev(node, "c_f", 355.0) * 1e6)
    else:
        c.mat = dict(MATERIALS[mk])
    m = c.mat
    if m["kind"] == "steel":
        m["f_t"] = m["fy"]; m["f_c"] = m["fy"]; m["f_b"] = m["fy"]; m["f_v"] = m["fy"] / math.sqrt(3.0)
    elif m["kind"] == "timber":
        k = 0.8 / 1.25                                    # kmod (medium-term, service class 1-2) / gamma_M (glulam)
        m["f_t"] = m["fy"] * 0.8 * k; m["f_c"] = m["fy"] * k; m["f_b"] = m["fy"] * k; m["f_v"] = m["fv"] * k
    else:
        m["f_c"] = 0.85 * m["fck"] / 1.5; m["f_t"] = m["fctm"]; m["f_b"] = m["fctm"]; m["f_v"] = None
    ui = int(_ev(node, "units", 0))
    c.us, c.unit_name = UNIT_SCALE[ui], UNIT_NAMES[ui]
    c.pts = geo.points(); c.n = len(c.pts)
    c.V0 = np.array([list(p.position()) for p in c.pts], dtype=float).reshape(-1, 3)
    c.V = c.V0 * c.us
    c.gdir = _unit(_ev(node, "gravity_dir", (0.0, -1.0, 0.0)))
    c.wdir = _unit(_ev(node, "wind_dir", (0.0, 0.0, 1.0)))
    c.gD, c.gL = float(_ev(node, "gamma_dead", 1.35)), float(_ev(node, "gamma_live", 1.5))
    c.psiW, c.psiL = float(_ev(node, "psi_wind", 0.6)), float(_ev(node, "psi_live", 0.7))
    c.wind_both = bool(_ev(node, "wind_both", 1))
    c.stab_check = bool(_ev(node, "stab_check", 1))

    def grp(name):
        name = (name or "").strip()
        if not name: return [], name
        g = geo.findPointGroup(name)
        if g is None: raise RuntimeError("Point group '%s' not found. Create it with a Group node, or clear the field." % name)
        return [p.number() for p in g.points()], name
    c.fixed, c.fixed_name = grp(_ev(node, "fixed_group", ""))
    c.pinned, c.pinned_name = grp(_ev(node, "pinned_group", ""))
    c.roller, c.roller_name = grp(_ev(node, "roller_group", ""))
    c.roller_axis = int(_ev(node, "roller_axis", 0))
    c.load_pts, c.load_name = grp(_ev(node, "load_group", ""))
    if not (c.fixed or c.pinned):
        raise RuntimeError("No supports: set a Fixed or Pinned support group (Supports tab).")
    c.sup_nodes = sorted(set(c.fixed) | set(c.pinned) | set(c.roller))
    c.height = float(np.ptp(c.V @ -c.gdir)) if c.n else 0.0
    if c.n > 1:
        ref = np.array([1.0, 0, 0]) if abs(c.gdir[0]) < 0.9 else np.array([0, 0, 1.0])
        a1 = _unit(ref - (ref @ c.gdir) * c.gdir); a2 = np.cross(c.gdir, a1)
        c.span = float(max(np.ptp(c.V @ a1), np.ptp(c.V @ a2)))
    else:
        c.span = 0.0
    ext = float(np.ptp(c.V, axis=0).max()) if c.n else 0.0
    if ext > 1000: c.warn.append("Model is %.0f m across - check Units (Structure Type tab): is it modelled in cm or mm?" % ext)
    if 0 < ext < 0.05: c.warn.append("Model is only %.3f m across - check Units (Structure Type tab)." % ext)
    _zup_hint(c, node)
    return c

def _zup_hint(c, node):
    """Warn when a model looks Z-up but gravity is still Houdini's default -Y."""
    g = _ev(node, "gravity_dir", (0.0, -1.0, 0.0))
    if c.n < 2 or not c.sup_nodes or tuple(round(float(x), 6) for x in g) != (0.0, -1.0, 0.0): return
    ext = np.ptp(c.V, axis=0); big = float(ext.max())
    if big <= 0 or ext[2] < 0.2 * big: return
    S = c.V[c.sup_nodes]; tol = 0.01 * big
    at_zmin = bool(np.all(S[:, 2] <= c.V[:, 2].min() + tol))
    at_ymin = ext[1] > tol and bool(np.all(S[:, 1] <= c.V[:, 1].min() + tol))
    if at_zmin and not at_ymin:
        c.warn.append("Model may be Z-up: every support sits at the lowest Z and the structure rises along Z, "
                      "but Gravity Direction is (0, -1, 0). If Z is up, set Gravity Direction to (0, 0, -1) (Loads tab).")

def check_connectivity(c):
    """Every connected piece must touch a support; duplicate (unfused) points are reported."""
    rows, cols, used = [], [], set()
    for pr in c.geo.prims():
        ids = [v.point().number() for v in pr.vertices()]
        used.update(ids)
        for k in range(len(ids)):
            for j in range(k + 1, len(ids)):
                rows.append(ids[k]); cols.append(ids[j])
    if not rows: raise RuntimeError("No primitives (members / polygons / tets) found on input 1.")
    ncomp, lab = _components(c.n, rows, cols)
    useds = set(used); used = sorted(used)
    comps = sorted({lab[i] for i in used})
    supc = {lab[s] for s in c.sup_nodes if s in useds}
    floating = [k for k in comps if k not in supc]
    P = c.V[used]; tol = 1e-4 * max(float(np.ptp(P, axis=0).max()), 1e-6)
    ndup = _count_close_pairs(P, tol)
    off = [s for s in c.sup_nodes if s not in useds]
    if off: c.warn.append("%d support points are not part of any member/polygon - they do nothing" % len(off))
    if floating:
        npts = sum(1 for i in used if lab[i] in floating)
        msg = ("Structure is in %d separate pieces and %d of them (%d points) touch no support - they would fall.\n"
               % (len(comps), len(floating), npts))
        if ndup:
            msg += "%d pairs of points sit on top of each other: joints are NOT connected. Add a Fuse SOP before this node." % ndup
        else:
            msg += "Connect the pieces (shared points at joints) or add supports to every piece."
        raise RuntimeError(msg)
    if ndup:
        c.warn.append("%d duplicate points at the same position - those joints are not connected (use a Fuse SOP)" % ndup)
    c.n_pieces = len(comps)

# ---------------------------------------------------------------- loads -----------------------
def plan_area_of(c, idx):
    if len(idx) < 3: return 0.0
    P = c.V[idx]; P = P - np.outer(P @ c.gdir, c.gdir)
    _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    u = (P - P.mean(0)) @ vt[0]; v = (P - P.mean(0)) @ vt[1]
    return float(np.ptp(u) * np.ptp(v))

def load_objects(c):
    objs = []
    ins = c.node.inputs()
    if len(ins) > 1 and ins[1] is not None:
        lg = ins[1].geometry()
        for lp in lg.points():
            m = lp.attribValue("mass_kg") if lg.findPointAttrib("mass_kg") else 0.0
            r = lp.attribValue("pscale") if lg.findPointAttrib("pscale") else 1.0
            nm = lp.attribValue("name") if lg.findPointAttrib("name") else "load%d" % lp.number()
            objs.append(dict(name=nm, mass=float(m), r=float(r) * c.us, pos=np.array(lp.position(), dtype=float) * c.us))
    return objs

def apply_load_objects(c, F, candidates):
    """Mass of each load object, spread over candidate points within its radius (measured across gravity)."""
    cand = np.array(candidates if len(candidates) else range(c.n))
    Pc = c.V[cand]; Pc_h = Pc - np.outer(Pc @ c.gdir, c.gdir)
    info = []
    for o in c.objs:
        ph = o["pos"] - (o["pos"] @ c.gdir) * c.gdir
        d = np.linalg.norm(Pc_h - ph, axis=1)
        sel = cand[d <= o["r"]]
        if len(sel) >= 2:
            F[sel, :3] += (o["mass"] * GRAV / len(sel)) * c.gdir
        else:
            k = min(4, len(cand)); near = np.argsort(d)[:k]
            w = 1.0 / np.maximum(d[near], 1e-3); w /= w.sum()
            for j, wj in zip(cand[near], w): F[j, :3] += (o["mass"] * GRAV * wj) * c.gdir
            sel = cand[near]
        info.append((o, len(sel)))
    return info

def apply_force_attrib(c, F):
    if c.geo.findPointAttrib("force") is None: return 0.0
    vals = np.array(c.geo.pointFloatAttribValues("force")).reshape(-1, 3)
    F[:, :3] += vals
    return float(np.abs(vals).sum())

def wind_setup(c):
    c.wind_v = float(_ev(c.node, "wind_speed", 0.0))
    c.wind_method = int(_ev(c.node, "wind_method", 0))          # 0 = EN 1991-1-4, 1 = basic 1/2 rho v^2
    c.terrain = int(_ev(c.node, "terrain_cat", 2))
    c.ground_h = float(_ev(c.node, "ground_height", 0.0))
    c.z_low = float(np.min(c.V @ -c.gdir)) if c.n else 0.0
    c.q_min, c.q_max, c.wind_total = float("inf"), 0.0, 0.0

def qp_at(c, pos):
    """Peak velocity pressure [Pa] at a point (EN 1991-1-4 eq. 4.8, co = 1, kI = 1)."""
    v = c.wind_v
    if v <= 0: return 0.0
    if c.wind_method == 1:
        q = 0.5 * RHO_AIR * v * v
    else:
        z = float(pos @ -c.gdir) - c.z_low + c.ground_h
        z0, zmin = TERRAIN[c.terrain]
        z = min(max(z, zmin), 200.0)
        kr = 0.19 * (z0 / 0.05) ** 0.07
        lnz = math.log(z / z0)
        vm = kr * lnz * v
        q = (1.0 + 7.0 / lnz) * 0.5 * RHO_AIR * vm * vm
    c.q_min = min(c.q_min, q); c.q_max = max(c.q_max, q)
    return q


# ---------------------------------------------------------------- combinations ----------------
def make_combos(c, hasL, hasW):
    """EN 1990 eq. 6.10 ULS combinations (dead factor, live factor, wind factor). Negative wind = reversed."""
    gG, gQ = c.gD, c.gL
    Ls = (0.0, gQ * c.psiL, gQ) if hasL else (0.0,)
    if hasW:
        Ws = [0.0, gQ * c.psiW, gQ] + ([-gQ * c.psiW, -gQ] if c.wind_both else [])
    else:
        Ws = [0.0]
    out = []
    for gd in (gG, 1.0):
        for gl in Ls:
            for gw in Ws:
                if gQ > 0 and abs(gl - gQ) < 1e-9 and abs(abs(gw) - gQ) < 1e-9: continue   # only one leading action
                t = (round(gd, 4), round(gl, 4), round(gw, 4))
                if t not in out: out.append(t)
    return out

def combo_label(t):
    gd, gl, gw = t
    s = "%.2fD" % gd
    if gl: s += " + %.2fL" % gl
    if gw: s += (" + %.2fW" % gw) if gw > 0 else (" + %.2fW reversed" % -gw)
    return s

def stability_combos(c, hasL, hasW):
    out = [("gravity", (c.gD, c.gL if hasL else 0.0, c.gL * c.psiW if hasW else 0.0))]
    if hasW: out.append(("wind", (c.gD, c.gL * c.psiL if hasL else 0.0, c.gL)))
    return out

def stability_verdict(c):
    vals = [a for _, a in c.alpha if a is not None]
    c.alpha_min = min(vals) if vals else None
    c.amp = 1.0; c.stab_fail = False
    if c.alpha_min is None: return
    if c.alpha_min < 3.0: c.stab_fail = True
    elif c.alpha_min < 10.0: c.amp = 1.0 / (1.0 - 1.0 / c.alpha_min)

# ---------------------------------------------------------------- CalculiX io -----------------
def run_ccx(inp, ccx):
    _stage("Running CalculiX: %s" % os.path.basename(os.path.dirname(inp)))
    ok, log, frd = _ccx_exec(inp, ccx_bin=ccx)
    if not ok: raise RuntimeError("CalculiX failed:\n" + log[-1500:])
    return frd

def parse_frd(frd, n, V=None, tol=None):
    """Displacements (n,3), stress tensors per node (list), reaction forces (n,3).
    If V is given, expanded nodes (shells) are snapped back to the nearest original node."""
    coords, disp, stress, forc = {}, {}, {}, {}
    block = None
    for ln in open(frd):
        if ln.startswith("    2C"):
            block = "C"; continue
        if ln.startswith(" -4"):
            block = "U" if "DISP" in ln else ("S" if "STRESS" in ln else ("F" if "FORC" in ln else None)); continue
        if ln.startswith(" -3"):
            block = None; continue
        if block and ln.startswith(" -1"):
            try:
                nid = int(ln[3:13]); body = ln[13:]
                vals3 = (float(body[0:12]), float(body[12:24]), float(body[24:36])) if block != "S" else None
                if block == "C": coords[nid] = vals3
                elif block == "U": disp[nid] = vals3
                elif block == "F": forc[nid] = vals3
                elif block == "S": stress[nid] = [float(body[k:k + 12]) for k in range(0, 72, 12)]
            except ValueError:
                pass
    U = np.zeros((n, 3)); cntU = np.zeros(n); RF = np.zeros((n, 3))
    S_list = [[] for _ in range(n)]
    if V is not None:
        ids = list(coords)
        dist, near = _nearest(V, np.array([coords[k] for k in ids]))
        nmap = {k: j for k, j, dd in zip(ids, near, dist) if tol is None or dd <= tol}
    else:
        nmap = {k: k - 1 for k in coords if 1 <= k <= n}
    for k, u in disp.items():
        j = nmap.get(k)
        if j is not None: U[j] += u; cntU[j] += 1
    for k, s in stress.items():
        j = nmap.get(k)
        if j is not None: S_list[j].append(s)
    for k, f in forc.items():
        j = nmap.get(k)
        if j is not None: RF[j] += f
    U[cntU > 0] /= cntU[cntU > 0][:, None]
    return U, S_list, RF

def parse_buckle(dat):
    """Smallest positive buckling factor from a CalculiX .dat file (None if not found)."""
    if not os.path.exists(dat): return None
    txt = open(dat).read()
    i = txt.find("B U C K L I N G")
    if i < 0: return None
    vals = []
    for ln in txt[i:].splitlines()[1:]:
        p = ln.split()
        if len(p) == 2:
            try: int(p[0]); vals.append(float(p[1]))
            except ValueError: pass
    pos = [v for v in vals if v > 0]
    return min(pos) if pos else None

def bc_lines(c, rot=False):
    L = []
    for p in c.fixed: L.append("%d, 1, %d" % (p + 1, 6 if rot else 3))
    for p in c.pinned: L.append("%d, 1, 3" % (p + 1))
    for p in c.roller:
        for d in range(3):
            if d != c.roller_axis: L.append("%d, %d, %d" % (p + 1, d + 1, d + 1))
    return L

def write_job(path, c, elem_blocks, section_blocks, Fcase, E_override=None, step="static", nmodes=4):
    with open(path, "w") as f:
        f.write("*NODE, NSET=Nall\n")
        for i, v in enumerate(c.V): f.write("%d, %.6E, %.6E, %.6E\n" % (i + 1, v[0], v[1], v[2]))
        for b in elem_blocks: f.write(b)
        f.write("*MATERIAL, NAME=MAT\n*ELASTIC\n%.6E, %.4f\n" % (E_override or c.mat["E"], c.mat["nu"]))
        for s in section_blocks: f.write(s)
        f.write("*BOUNDARY\n" + "\n".join(bc_lines(c, rot=(c.type == 2))) + "\n")
        f.write("*STEP\n" + ("*BUCKLE\n%d\n" % nmodes if step == "buckle" else "*STATIC\n"))
        rows = [(i, d, Fcase[i, d]) for i in range(c.n) for d in range(3) if abs(Fcase[i, d]) > 0]
        if rows:
            f.write("*CLOAD\n")
            for i, d, v in rows: f.write("%d, %d, %.6E\n" % (i + 1, d + 1, v))
        if step == "buckle": f.write("*NODE FILE\nU\n*END STEP\n")
        else: f.write("*NODE FILE\nU, RF\n*EL FILE\nS\n*END STEP\n")

def ccx_buckle(c, wd, ccx, blocks, sblocks, Fc, tag, E_override=None):
    d = os.path.join(wd, "buckle_" + tag); os.makedirs(d, exist_ok=True)
    inp = os.path.join(d, "job.inp")
    write_job(inp, c, blocks, sblocks, Fc, E_override, step="buckle")
    frd = run_ccx(inp, ccx)
    return parse_buckle(os.path.splitext(frd)[0] + ".dat")

def store_reactions(c, R, Fapp):
    """R: case -> (n,3) reaction at every node, Fapp: case -> total applied (3,). Sign made consistent."""
    c.Rsup, c.Rtot, c.Fapp = {}, {}, {}
    for k in "DLW":
        Rk = np.asarray(R[k]); tot = Rk[c.sup_nodes].sum(0) if len(c.sup_nodes) else np.zeros(3)
        if float(tot @ Fapp[k]) > 0: Rk = -Rk; tot = -tot
        c.Rsup[k] = Rk[c.sup_nodes]; c.Rtot[k] = tot; c.Fapp[k] = Fapp[k]

# ---------------------------------------------------------------- members (truss/beam) --------
def read_members(c):
    geo = c.geo
    default_sec = _ev(c.node, "default_section", "HEB300")
    ltb_all = int(_ev(c.node, "ltb_mode", 0)) == 1
    M = []
    has = lambda n: geo.findPrimAttrib(n) is not None
    for pr in geo.prims():
        vs = pr.vertices()
        if len(vs) != 2:
            raise RuntimeError("Prim %d has %d points. TRUSS/BEAM need 2-point lines (use Convert Line / Ends)." % (pr.number(), len(vs)))
        sec_name = (pr.attribValue("section") if has("section") else "") or ""
        if sec_name in SECTIONS:
            sp = dict(SECTIONS[sec_name])
        elif sec_name.startswith("RECT") or (has("sec_b") and has("sec_h") and not sec_name):
            b = pr.attribValue("sec_b") if has("sec_b") else 0.3; h = pr.attribValue("sec_h") if has("sec_h") else 0.3
            sp = rect_section(b, h); sec_name = "RECT %.0fx%.0f" % (b * 1000, h * 1000)
        elif sec_name.startswith("CIRC") or (has("sec_d") and not sec_name):
            d = pr.attribValue("sec_d") if has("sec_d") else 0.3
            sp = circ_section(d); sec_name = "CIRC %.0f" % (d * 1000)
        else:
            if sec_name: raise RuntimeError("Unknown section '%s' on prim %d. Use one of: %s, or RECT / CIRC with sec_b, sec_h, sec_d."
                                            % (sec_name, pr.number(), ", ".join(SECTIONS)))
            if default_sec not in SECTIONS: raise RuntimeError("Unknown default section %s" % default_sec)
            sp = dict(SECTIONS[default_sec]); sec_name = default_sec + "*"
        role = (pr.attribValue("role") if has("role") else "member") or "member"
        restrained = ltb_all or (has("restrained") and int(pr.attribValue("restrained")) == 1)
        a, b = vs[0].point().number(), vs[1].point().number()
        d = c.V[b] - c.V[a]; L = float(np.linalg.norm(d))
        if L <= 0: continue
        M.append(dict(a=a, b=b, sec=sec_name, sp=sp, role=role, L=L, e=d / L, prim=pr, restrained=restrained))
    if not M: raise RuntimeError("No members found.")
    deg = np.zeros(c.n, int)
    for m in M: deg[m["a"]] += 1; deg[m["b"]] += 1
    sup = set(c.sup_nodes)
    # physical members: collinear segments of the same section joined at an unsupported point with nothing
    # else attached are ONE member - its full length is the buckling / lateral-torsional length.
    parent = list(range(len(M)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    at = {}
    for i, m in enumerate(M):
        at.setdefault(m["a"], []).append(i); at.setdefault(m["b"], []).append(i)
    for p, ms in at.items():
        if len(ms) == 2 and p not in sup:
            i, j = ms
            if M[i]["sec"] == M[j]["sec"] and abs(float(M[i]["e"] @ M[j]["e"])) > 0.999:
                parent[find(i)] = find(j)
    chains = {}
    for i in range(len(M)): chains.setdefault(find(i), []).append(i)
    for g in chains.values():
        cnt = {}
        for i in g:
            for p in (M[i]["a"], M[i]["b"]): cnt[p] = cnt.get(p, 0) + 1
        ends = [p for p, k in cnt.items() if k == 1]
        cant = any(deg[p] == 1 and p not in sup for p in ends)
        Lb = sum(M[i]["L"] for i in g)
        for i in g: M[i].update(Lb=Lb, chain=g, cantilever=cant, chain_ref=ends[0] if ends else M[g[0]]["a"])
    return M

def tributary_weights(c, idx, step=None):
    """Tributary share of each loaded node: sample the plan rectangle and give each sample to the nearest node."""
    P = c.V[idx]; P = P - np.outer(P @ c.gdir, c.gdir)
    _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    uv = np.c_[(P - P.mean(0)) @ vt[0], (P - P.mean(0)) @ vt[1]]
    lo, hi = uv.min(0), uv.max(0)
    step = step or max((hi - lo).max() / 200.0, 1e-3)
    gu = np.arange(lo[0] + step / 2, hi[0], step); gv = np.arange(lo[1] + step / 2, hi[1], step)
    if len(gu) == 0 or len(gv) == 0: return np.full(len(idx), 1.0 / len(idx))
    G = np.array(np.meshgrid(gu, gv)).reshape(2, -1).T
    _, near = _nearest(uv, G)
    cnt = np.bincount(near, minlength=len(idx)).astype(float)
    return cnt / cnt.sum()

def _patch_uv(c, idx):
    """Plan coordinates of points (projected along gravity, principal axes as in tributary_weights)."""
    P = c.V[idx]; P = P - np.outer(P @ c.gdir, c.gdir)
    _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    return np.c_[(P - P.mean(0)) @ vt[0], (P - P.mean(0)) @ vt[1]]

def _hull(uv):
    """Convex hull (counter-clockwise) of 2D points, monotone chain."""
    pts = sorted(set(map(tuple, np.round(np.asarray(uv, dtype=float), 9))))
    if len(pts) < 3: return np.zeros((0, 2))
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])

def _poly_area(h):
    if len(h) < 3: return 0.0
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))

def _inside_hull(G, h, strict=False):
    """Points inside a counter-clockwise convex hull (strict: not on its edges)."""
    ok = np.ones(len(G), dtype=bool)
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        e = b - a; le = max(float(np.hypot(*e)), 1e-12)
        cr = e[0] * (G[:, 1] - a[1]) - e[1] * (G[:, 0] - a[0])
        ok &= (cr > 1e-6 * le * le) if strict else (cr >= -1e-9 * le)
    return ok

def _plan_axes(c):
    g = c.gdir
    ref = np.array([1.0, 0, 0]) if abs(g[0]) < 0.9 else np.array([0, 0, 1.0])
    a1 = _unit(ref - (ref @ g) * g)
    return a1, np.cross(g, a1)

def load_patches(c, lp, M):
    """Split the loaded points into flat floors and sloped or curved roof surfaces.
    A height level is a floor when its points are joined mainly by members at that level (columns and
    hangers are ignored) and it is not the edge ring of a roof; every other loaded point belongs to a roof
    surface, and each connected surface is loaded once on its plan outline. Before v2.0.3 every height level was loaded as its own floor,
    which overloaded curved roofs many times over."""
    lp = list(lp); lps = set(lp)
    hgt = np.round((c.V[lp] @ -c.gdir) / 0.1) * 0.1
    lev = dict(zip(lp, hgt))
    flat, slope, links = {}, {}, []             # member ends per point: level members / sloped members
    for m in M:
        a, b = m["a"], m["b"]
        if a not in lps or b not in lps: continue
        d = c.V[b] - c.V[a]; L = float(np.linalg.norm(d))
        plan = float(np.linalg.norm(d - (d @ c.gdir) * c.gdir))
        if lev[a] == lev[b]: tgt = flat
        elif plan < 0.2 * L: continue           # columns and hangers do not join or split floors
        else: tgt = slope; links.append((a, b))
        tgt[a] = tgt.get(a, 0) + 1; tgt[b] = tgt.get(b, 0) + 1
    total = _poly_area(_hull(_patch_uv(c, lp))) if len(lp) >= 3 else 0.0
    by_lev = {}
    for p in lp: by_lev.setdefault(lev[p], []).append(p)
    floors, rest = [], []
    for L in sorted(by_lev):
        idx = by_lev[L]
        nf = sum(flat.get(p, 0) for p in idx); ns = sum(slope.get(p, 0) for p in idx)
        if (len(idx) >= 3 and nf > 0 and nf >= 2 * ns
                and _poly_area(_hull(_patch_uv(c, idx))) >= 0.05 * total):
            floors.append(idx)
        else:
            rest.extend(idx)
    # A level whose sloped members climb to roof points inside its own outline is the edge of a dome or
    # pitched roof, not a floor: hand it back to the roof surface (repeat, rings can be nested).
    a1, a2 = _plan_axes(c)
    changed = True
    while changed and floors and rest:
        changed = False; rs = set(rest)
        for F in list(floors):
            fs = set(F)
            tg = {q for a, b in links for p, q in ((a, b), (b, a)) if p in fs and q in rs}
            if not tg: continue
            h = _hull(np.c_[c.V[F] @ a1, c.V[F] @ a2])
            if len(h) < 3: continue
            T = np.array(sorted(tg))
            inside = _inside_hull(np.c_[c.V[T] @ a1, c.V[T] @ a2], h, strict=True)
            if inside.mean() >= 0.5:
                floors.remove(F); rest.extend(F); changed = True
    if not rest: return floors
    loc = {p: i for i, p in enumerate(rest)}
    rows = [loc[m["a"]] for m in M if m["a"] in loc and m["b"] in loc]
    cols = [loc[m["b"]] for m in M if m["a"] in loc and m["b"] in loc]
    _, lab = _components(len(rest), rows, cols)
    groups = {}
    for p, l in zip(rest, lab): groups.setdefault(int(l), []).append(p)
    surfaces, loose = [], []
    for g in groups.values():
        (surfaces if len(g) >= 3 else loose).append(g)
    if loose:                                   # unconnected points: one patch per height level, as before
        lv = {}
        for g in loose:
            for p in g: lv.setdefault(lev[p], []).append(p)
        surfaces += list(lv.values())
    return floors + surfaces

def patch_area_weights(c, idx):
    """Plan area of a load patch (its convex outline) and each node's tributary share of it."""
    if len(idx) < 3: return 0.0, None
    uv = _patch_uv(c, idx); h = _hull(uv); a_ = _poly_area(h)
    if a_ <= 0: return 0.0, None
    lo, hi = uv.min(0), uv.max(0)
    step = max((hi - lo).max() / 200.0, 1e-3)
    gu = np.arange(lo[0] + step / 2, hi[0], step); gv = np.arange(lo[1] + step / 2, hi[1], step)
    if len(gu) == 0 or len(gv) == 0: return a_, np.full(len(idx), 1.0 / len(idx))
    G = np.array(np.meshgrid(gu, gv)).reshape(2, -1).T
    G = G[_inside_hull(G, h)]
    if len(G) == 0: return a_, np.full(len(idx), 1.0 / len(idx))
    _, near = _nearest(uv, G)
    cnt = np.bincount(near, minlength=len(idx)).astype(float)
    return a_, cnt / cnt.sum()

def member_loads(c, M):
    """Nodal forces (n,6) and member line loads per case D/L/W."""
    F = {k: np.zeros((c.n, 6)) for k in "DLW"}
    qline = {k: [] for k in "DLW"}
    c.self_kg = 0.0
    for m in M:
        w = m["sp"]["A"] * c.mat["rho"]; c.self_kg += w * m["L"]
        qline["D"].append((m, w * GRAV * c.gdir))
    extra = float(_ev(c.node, "extra_dead", 0.0))      # kg/m2 on load group plan area
    q_live = float(_ev(c.node, "area_load", 0.0))      # kN/m2
    lp = c.load_pts
    c.area = 0.0
    if lp:
        for idx in load_patches(c, lp, M):                   # flat floors + sloped / curved roofs
            a_, w = patch_area_weights(c, idx)
            if a_ <= 0: continue
            c.area += a_
            for k, val in (("D", extra * GRAV), ("L", q_live * 1000.0)):
                if val: F[k][idx, :3] += np.outer(w * val * a_, c.gdir)
    c.obj_info = apply_load_objects(c, F["L"], lp) if c.objs else []
    c.force_sum = apply_force_attrib(c, F["L"])
    if c.wind_v > 0:
        cf = float(_ev(c.node, "wind_cf", 1.8))
        for m in M:
            q = qp_at(c, 0.5 * (c.V[m["a"]] + c.V[m["b"]]))
            lperp = m["L"] * math.sqrt(max(0.0, 1 - float(m["e"] @ c.wdir) ** 2))
            f = q * cf * lperp * m["sp"]["h"]; c.wind_total += f
            if f > 0: qline["W"].append((m, (f / m["L"]) * c.wdir))
    return F, qline

def lump_line_loads(F, qline):
    for m, qv in qline:
        F[m["a"], :3] += qv * m["L"] / 2; F[m["b"], :3] += qv * m["L"] / 2

# --- built-in 3D frame solver -----------------------------------------------------------------
def _local_axes(e, up):
    if abs(float(e @ up)) > 0.99: up = np.array([1.0, 0, 0]) if abs(e[0]) < 0.9 else np.array([0, 0, 1.0])
    z = _unit(np.cross(e, up)); y = np.cross(z, e)
    return np.vstack([e, y, z])

def _k_local(E, G, A, Iy, Iz, J, L):
    k = np.zeros((12, 12))
    a = E * A / L; t = G * J / L
    k[0, 0] = k[6, 6] = a; k[0, 6] = k[6, 0] = -a
    k[3, 3] = k[9, 9] = t; k[3, 9] = k[9, 3] = -t
    for (v1, r1, v2, r2, I, s) in ((1, 5, 7, 11, Iz, 1), (2, 4, 8, 10, Iy, -1)):
        c1 = 12 * E * I / L ** 3; c2 = 6 * E * I / L ** 2; c3 = 4 * E * I / L; c4 = 2 * E * I / L
        k[v1, v1] = k[v2, v2] = c1; k[v1, v2] = k[v2, v1] = -c1
        k[v1, r1] = k[r1, v1] = s * c2; k[v1, r2] = k[r2, v1] = s * c2
        k[v2, r1] = k[r1, v2] = -s * c2; k[v2, r2] = k[r2, v2] = -s * c2
        k[r1, r1] = k[r2, r2] = c3; k[r1, r2] = k[r2, r1] = c4
    return k

def _kg_local(P, L):
    """Geometric stiffness of a 3D beam element, axial force P (tension positive)."""
    kg = np.zeros((12, 12))
    a, b, d, e = 6.0 / 5.0, L / 10.0, 2.0 * L * L / 15.0, -L * L / 30.0
    for (v1, r1, v2, r2, s) in ((1, 5, 7, 11, 1), (2, 4, 8, 10, -1)):
        kg[v1, v1] = kg[v2, v2] = a; kg[v1, v2] = kg[v2, v1] = -a
        kg[v1, r1] = kg[r1, v1] = s * b; kg[v1, r2] = kg[r2, v1] = s * b
        kg[v2, r1] = kg[r1, v2] = -s * b; kg[v2, r2] = kg[r2, v2] = -s * b
        kg[r1, r1] = kg[r2, r2] = d; kg[r1, r2] = kg[r2, r1] = e
    return kg * (P / L)

def frame_build(c, M, nseg):
    E = c.mat["E"]; G = E / (2 * (1 + c.mat["nu"])); up = -c.gdir
    nodes = list(c.V); subs = []
    for mi, m in enumerate(M):
        chain = [m["a"]]
        for s in range(1, nseg):
            nodes.append(c.V[m["a"]] + m["e"] * m["L"] * s / nseg); chain.append(len(nodes) - 1)
        chain.append(m["b"])
        for s in range(nseg): subs.append((mi, chain[s], chain[s + 1]))
    ndof = 6 * len(nodes)
    rows, cols, vals, cache = [], [], [], []
    for (mi, i, j) in subs:
        m = M[mi]; sp = m["sp"]; L = m["L"] / nseg
        Rm = _local_axes(m["e"], up)
        T = np.zeros((12, 12))
        for b in range(4): T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = Rm
        kl = _k_local(E, G, sp["A"], sp["Iw"], sp["Is"], sp["J"], L)    # strong axis bends in the 'up' plane
        kg = T.T @ kl @ T
        dofs = np.r_[6 * i:6 * i + 6, 6 * j:6 * j + 6]
        rows.append(np.repeat(dofs, 12)); cols.append(np.tile(dofs, 12)); vals.append(kg.ravel())
        cache.append((mi, dofs, kl, T, Rm, L))
    K = _assemble(rows, cols, vals, ndof)
    kmax = float(_diag(K).max()) or 1.0
    spring = np.zeros(ndof)
    for p in list(c.pinned) + list(c.roller): spring[6 * p + 3:6 * p + 6] += 1e-9 * kmax
    K = _add_diag(K, spring)
    fixed = set()
    for p in c.fixed: fixed.update(range(6 * p, 6 * p + 6))
    for p in c.pinned: fixed.update(range(6 * p, 6 * p + 3))
    for p in c.roller: fixed.update(6 * p + d for d in range(3) if d != c.roller_axis)
    free = np.array(sorted(set(range(ndof)) - fixed))
    Kff = _sub(K, free)
    dg = _diag(Kff)
    if np.any(dg == 0): Kff = _add_diag(Kff, (dg == 0) * 1e-6 * max(dg.max(), 1.0))
    FB = Ctx()
    FB.ndof, FB.K, FB.free, FB.Kff, FB.cache, FB.nseg = ndof, K, free, (Kff.tocsc() if HAVE_SCIPY else Kff), cache, nseg
    try:
        FB.lu = _factor(FB.Kff)
    except RuntimeError:
        raise RuntimeError("The frame is a mechanism (singular stiffness): it can move without resistance. "
                           "Check supports (at least one Fixed, or enough Pinned points) and that joints are fused.")
    return FB

def frame_case(c, FB, M, F_nodal, qline):
    Fg = np.zeros(FB.ndof); Fg[:6 * c.n] += F_nodal.reshape(-1)
    qmap = {}
    for m, qv in qline: qmap[id(m)] = qmap.get(id(m), np.zeros(3)) + qv
    feqs = np.zeros((len(FB.cache), 12))
    for s, (mi, dofs, kl, T, Rm, L) in enumerate(FB.cache):
        q = qmap.get(id(M[mi]))
        if q is None: continue
        ql = Rm @ q; feq = np.zeros(12)
        feq[0] = feq[6] = ql[0] * L / 2
        feq[1] = feq[7] = ql[1] * L / 2; feq[5] = ql[1] * L * L / 12; feq[11] = -ql[1] * L * L / 12
        feq[2] = feq[8] = ql[2] * L / 2; feq[4] = -ql[2] * L * L / 12; feq[10] = ql[2] * L * L / 12
        feqs[s] = feq; Fg[dofs] += T.T @ feq
    u = np.zeros(FB.ndof)
    if np.any(Fg): u[FB.free] = FB.lu.solve(Fg[FB.free])
    Eend = np.zeros((len(FB.cache), 12))
    for s, (mi, dofs, kl, T, Rm, L) in enumerate(FB.cache):
        Eend[s] = kl @ (T @ u[dofs]) - feqs[s]
    R = (FB.K @ u - Fg).reshape(-1, 6)[:c.n, :3]
    Fapp = Fg.reshape(-1, 6)[:, :3].sum(0)
    return u.reshape(-1, 6)[:c.n, :3], R, Eend, Fapp

def _lanczos_max(mv, n, kmax=400, tol=1e-10):
    """Largest eigenvalue of a symmetric operator (Lanczos, full reorthogonalisation); None if not converged."""
    if n <= 60: return None
    rng = np.random.RandomState(7)
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    Q = np.zeros((min(kmax, n) + 1, n)); Q[0] = q
    al, be = [], []
    last = None
    for k in range(min(kmax, n)):
        w = mv(Q[k])
        a = float(Q[k] @ w); al.append(a)
        w = w - a * Q[k] - (be[-1] * Q[k - 1] if k else 0.0)
        w -= Q[:k + 1].T @ (Q[:k + 1] @ w)                 # full reorthogonalisation
        b = float(np.linalg.norm(w))
        T = np.diag(al) + (np.diag(be, 1) + np.diag(be, -1) if be else 0.0)
        th, S = np.linalg.eigh(T)
        top = float(th[-1]); resid = abs(b * S[-1, -1])
        if k >= 10 and resid <= tol * max(abs(top), 1e-30) and last is not None and abs(top - last) <= tol * max(abs(top), 1e-30):
            return top
        last = top
        if b < 1e-14 * max(abs(top), 1.0): return top      # invariant subspace found: exact
        be.append(b); Q[k + 1] = w / b
    return None


def _max_eig(A, Kff, lu=None):
    """Largest eigenvalue mu of A x = mu Kff x (Kff positive definite). Dense for small systems."""
    n = A.shape[0]
    if not HAVE_SCIPY:
        lu = lu if isinstance(lu, _DenseSPD) else _DenseSPD(np.asarray(Kff))
        A = np.asarray(A); Li = lu.Linv
        mv = lambda x: Li @ (A @ (Li.T @ x))           # C = L^-1 A L^-T, symmetric, same eigenvalues
        mu = _lanczos_max(mv, n)
        if mu is None:                                  # not converged: exact dense fallback
            C = Li @ A @ Li.T
            mu = float(np.linalg.eigvalsh(0.5 * (C + C.T)).max())
        return mu
    if n <= 400:
        from scipy.linalg import eigh
        mu = eigh(A.toarray(), Kff.toarray(), eigvals_only=True)
        return float(mu.max())
    from scipy.sparse.linalg import eigsh, splu, LinearOperator
    lu = lu or splu(Kff.tocsc())
    Minv = LinearOperator((n, n), matvec=lambda x: lu.solve(np.asarray(x, dtype=float).ravel()))
    mu = eigsh(A, k=6, M=Kff, Minv=Minv, which="LA", return_eigenvectors=False, maxiter=20000, tol=1e-8)
    return float(np.max(mu))

def frame_alpha(FB, Eend):
    """Elastic critical load factor alpha_cr for the member forces in Eend (None if it cannot be computed)."""
    _stage("Buckling analysis (alpha_cr)")
    rows, cols, vals = [], [], []
    anycomp = False
    for s, (mi, dofs, kl, T, Rm, L) in enumerate(FB.cache):
        P = Eend[s, 6]
        if abs(P) < 1e-6: continue
        if P < 0: anycomp = True
        kg = T.T @ _kg_local(P, L) @ T
        rows.append(np.repeat(dofs, 12)); cols.append(np.tile(dofs, 12)); vals.append(kg.ravel())
    if not anycomp: return float("inf")
    Kg = _assemble(rows, cols, vals, FB.ndof)
    A = -_sub(Kg, FB.free)
    if HAVE_SCIPY: A = A.tocsc()
    try:
        mu = _max_eig(A, FB.Kff, FB.lu)
        return 1.0 / mu if mu > 1e-12 else float("inf")
    except Exception:
        return None

def truss_alpha(c, M, Nmem):
    """Global elastic critical factor of a pin-jointed truss (member buckling is checked separately by chi)."""
    if not np.any(np.asarray(Nmem) < 0): return float("inf")
    nd = 3 * c.n
    rk, ck, vk, rg, cg, vg = [], [], [], [], [], []
    for m, N in zip(M, Nmem):
        e = m["e"]; ee = np.outer(e, e)
        k = c.mat["E"] * m["sp"]["A"] / m["L"] * ee
        g = (N / m["L"]) * (np.eye(3) - ee)
        dofs = np.r_[3 * m["a"]:3 * m["a"] + 3, 3 * m["b"]:3 * m["b"] + 3]
        for blk, rr, cc, vv in ((k, rk, ck, vk), (g, rg, cg, vg)):
            B = np.block([[blk, -blk], [-blk, blk]])
            rr.append(np.repeat(dofs, 6)); cc.append(np.tile(dofs, 6)); vv.append(B.ravel())
    K = _assemble(rk, ck, vk, nd)
    Kg = _assemble(rg, cg, vg, nd)
    fixed = set()
    for p in list(c.fixed) + list(c.pinned): fixed.update(range(3 * p, 3 * p + 3))
    for p in c.roller: fixed.update(3 * p + d for d in range(3) if d != c.roller_axis)
    free = np.array(sorted(set(range(nd)) - fixed))
    Kff = _sub(K, free)
    Kff = _add_diag(Kff, np.full(len(free), 1e-9 * max(_diag(Kff).max(), 1.0)))
    A = -_sub(Kg, free)
    if HAVE_SCIPY: Kff, A = Kff.tocsc(), A.tocsc()
    try:
        mu = _max_eig(A, Kff)
        return 1.0 / mu if mu > 1e-12 else float("inf")
    except Exception:
        return None

# --- member design checks ---------------------------------------------------------------------
def cb_factor(Mst):
    """Equivalent uniform moment factor from |M| at equally spaced stations (AISC Cb), 1.0 .. 2.5."""
    Mst = np.abs(np.asarray(Mst, dtype=float))
    if len(Mst) < 3 or Mst.max() <= 0: return 1.0
    x = np.linspace(0.0, 1.0, len(Mst))
    MA, MB, MC = np.interp([0.25, 0.5, 0.75], x, Mst)
    Mmax = Mst.max()
    return float(min(max(12.5 * Mmax / (2.5 * Mmax + 3 * MA + 4 * MB + 3 * MC), 1.0), 2.5))

def chi_lt(c, sp, L, Cb=1.0):
    """Lateral-torsional buckling reduction (EN 1993-1-1 6.3.2.3 rolled I; EN 1995-1-1 6.3.3 timber)."""
    mat = c.mat
    Le = max(float(_ev(c.node, "ltb_k", 1.0)) * L, 1e-6)
    E = mat["E"]; G = E / (2 * (1 + mat["nu"]))
    if sp["kind"] == "I":
        Iz = sp["Iw"]; Cw = Iz * (sp["h"] - sp["tf"]) ** 2 / 4.0
        Mcr = Cb * math.pi ** 2 * E * Iz / Le ** 2 * math.sqrt(Cw / Iz + Le ** 2 * G * sp["J"] / (math.pi ** 2 * E * Iz))
        lam = math.sqrt(sp["Ws"] * mat["f_b"] / Mcr)
        alpha = 0.34 if sp["h"] / sp["b"] <= 2.0 else 0.49
        lam0, beta = 0.4, 0.75
        if lam <= lam0: return 1.0
        phi = 0.5 * (1 + alpha * (lam - lam0) + beta * lam * lam)
        chi = 1.0 / (phi + math.sqrt(max(phi * phi - beta * lam * lam, 0.0)))
        return min(chi, 1.0, 1.0 / (lam * lam))
    if sp["kind"] == "rect" and mat["kind"] == "timber":
        b, h = sp["b"], sp["h"]
        if h / b < 1.5: return 1.0
        scrit = 0.78 * b * b * mat.get("E05", 0.83 * E) / (h * Le)
        lam = math.sqrt(mat["fy"] / scrit)
        if lam <= 0.75: return 1.0
        if lam <= 1.4: return 1.56 - 0.75 * lam
        return 1.0 / (lam * lam)
    return 1.0

def check_member(c, m, N, Ms=0.0, Mw=0.0, Vs=0.0, Vw=0.0, kbuck=1.0, Cb=1.0):
    mat = c.mat; sp = m["sp"]; A = sp["A"]
    if N >= 0:
        NRd = A * mat["f_t"]; chi = 1.0
    else:
        lam1 = math.pi * math.sqrt(mat["E"] / mat["f_c"])
        chi = _chi((kbuck * m["Lb"] / sp["iw"]) / lam1); NRd = chi * A * mat["f_c"]
    uN = abs(N) / NRd if NRd > 0 else 0.0
    chiLT = 1.0
    if Ms > 0 and not m["restrained"]:
        chiLT = chi_lt(c, sp, m["Lb"], 1.0 if m["cantilever"] else Cb)
    uV = 0.0
    if mat.get("f_v"):
        uV = max(Vs / (sp["Avs"] * mat["f_v"]), Vw / (sp["Avw"] * mat["f_v"]))
    red = 1.0
    if mat["kind"] == "steel" and uV > 0.5: red = max(1.0 - (2.0 * uV - 1.0) ** 2, 0.05)
    uM = Ms / (chiLT * sp["Ws"] * mat["f_b"] * red) + Mw / (sp["Ww"] * mat["f_b"] * red)
    u = max(uN + uM, uV)
    parts = []
    if abs(N) >= 1.0: parts.append("tension" if N >= 0 else "compression chi=%.2f" % chi)
    if Ms + Mw > 0: parts.append("bending" + (" LTB chi=%.2f" % chiLT if chiLT < 0.999 else ""))
    mode = " + ".join(parts)
    if uV >= uN + uM: mode = "shear"
    elif uV > 0.5: mode += " (high shear)"
    return u, dict(mode=mode, chi=chi, chiLT=chiLT, uV=uV)


# ---------------------------------------------------------------- analysis per type -----------
def _envelope_members(c, M, Nk, kbuck, beam=None):
    """Member check over every ULS combination. Nk: case -> axial (truss). beam: case -> end forces (nM, nseg, 12)."""
    hasL = c.hasL; hasW = c.hasW
    c.combos = make_combos(c, hasL, hasW)
    for m in M: m.update(util=-1.0, N=0.0, Ms=0.0, Mw=0.0, V=0.0, mode="", combo="")
    if beam is not None:   # station positions along each physical member (for the moment-shape factor Cb)
        nseg = beam["D"].shape[1]
        chains = {}
        for i, m in enumerate(M): chains.setdefault(id(m["chain"]), m["chain"])
        cinfo = []
        for g in chains.values():
            ref = c.V[M[g[0]]["chain_ref"]]; u = M[g[0]]["e"]
            xs = np.concatenate([((c.V[M[i]["a"]] + np.outer(np.linspace(0, 1, nseg + 1), M[i]["e"] * M[i]["L"])) - ref) @ u for i in g])
            cinfo.append((g, xs))
    for t in c.combos:
        if beam is None:
            Nc = t[0] * Nk["D"] + t[1] * Nk["L"] + t[2] * Nk["W"]
            for i, m in enumerate(M):
                u, info = check_member(c, m, float(Nc[i]), kbuck=kbuck)
                if u > m["util"]:
                    m.update(util=u, N=float(Nc[i]), mode=info["mode"], combo=combo_label(t))
        else:
            Ec = t[0] * beam["D"] + t[1] * beam["L"] + t[2] * beam["W"]          # (nM, nseg, 12)
            Nall = np.concatenate([-Ec[:, :, 0], Ec[:, :, 6]], axis=1)
            Nmin, Nmax = Nall.min(1), Nall.max(1)
            Mst = np.concatenate([np.abs(Ec[:, :1, 5]), np.abs(Ec[:, :, 11])], axis=1)   # strong-axis |M| at stations
            Ms = np.maximum(np.abs(Ec[:, :, 5]).max(1), np.abs(Ec[:, :, 11]).max(1))
            Mw = np.maximum(np.abs(Ec[:, :, 4]).max(1), np.abs(Ec[:, :, 10]).max(1))
            Vs = np.maximum(np.abs(Ec[:, :, 1]).max(1), np.abs(Ec[:, :, 7]).max(1))
            Vw = np.maximum(np.abs(Ec[:, :, 2]).max(1), np.abs(Ec[:, :, 8]).max(1))
            cbm = np.ones(len(M))
            for g, xs in cinfo:
                ms_ = np.concatenate([Mst[i] for i in g]); o = np.argsort(xs)
                x = xs[o]; x = (x - x[0]) / max(x[-1] - x[0], 1e-9)
                cb = cb_factor(np.interp(np.linspace(0, 1, 41), x, ms_[o]))
                for i in g: cbm[i] = cb
            for i, m in enumerate(M):
                cb = cbm[i]
                for N in ([Nmin[i]] if Nmin[i] < 0 else []) + ([Nmax[i]] if Nmax[i] > 0 else []) or [0.0]:
                    u, info = check_member(c, m, float(N), Ms[i], Mw[i], Vs[i], Vw[i], kbuck, cb)
                    if u > m["util"]:
                        m.update(util=u, N=float(N), Ms=float(Ms[i]), Mw=float(Mw[i]), V=float(max(Vs[i], Vw[i])),
                                 mode=info["mode"], combo=combo_label(t))

def truss_mechanism_check(c, M):
    """Stop with a clear message if a pin-jointed truss can move without resistance (a mechanism),
    instead of solving a singular system and reporting meaningless forces and deflections."""
    nd = 3 * c.n
    rk, ck, vk, used = [], [], [], set()
    for m in M:
        e = m["e"]; k = c.mat["E"] * m["sp"]["A"] / m["L"] * np.outer(e, e)
        dofs = np.r_[3 * m["a"]:3 * m["a"] + 3, 3 * m["b"]:3 * m["b"] + 3]
        rk.append(np.repeat(dofs, 6)); ck.append(np.tile(dofs, 6)); vk.append(np.block([[k, -k], [-k, k]]).ravel())
        used.update((m["a"], m["b"]))
    K = _assemble(rk, ck, vk, nd)
    fixed = set()
    for p in list(c.fixed) + list(c.pinned): fixed.update(range(3 * p, 3 * p + 3))
    for p in c.roller: fixed.update(3 * p + d for d in range(3) if d != c.roller_axis)
    free = np.array(sorted(d for d in set(range(nd)) - fixed if d // 3 in used))
    if len(free) == 0: return
    Kff = _sub(K, free)
    kmax = max(float(_diag(Kff).max()), 1e-30)
    Kr = _add_diag(Kff, np.full(len(free), 1e-9 * kmax))      # tiny springs keep the matrix invertible
    try:
        if HAVE_SCIPY and len(free) > 600:
            from scipy.sparse.linalg import eigsh
            lam, vec = eigsh(Kr.tocsc(), k=1, sigma=0, which="LM")
        elif len(free) <= 1500:
            A = Kr.toarray() if HAVE_SCIPY else np.asarray(Kr)
            lam, vec = np.linalg.eigh(A)
        else:
            return                                              # too large to check without SciPy
    except Exception:
        return
    if lam[0] > 1e-8 * kmax: return                             # stiff in every direction: not a mechanism
    u = np.zeros(nd); u[free] = vec[:, 0]
    p = int(np.argmax(np.linalg.norm(u.reshape(-1, 3), axis=1)))
    x, y, z = c.geo.points()[p].position()
    P = c.V[sorted(used)]; Pc = P - P.mean(0)
    _, sv, vt = np.linalg.svd(Pc, full_matrices=False)
    if len(sv) == 3 and sv[2] < 1e-6 * max(sv[0], 1e-12):
        nrm = vt[2]; up_ = u.reshape(-1, 3)[p]
        if abs(float(up_ @ nrm)) > 0.7 * float(np.linalg.norm(up_)):
            raise RuntimeError("The truss is flat and can swing out of its own plane (largest movement at point %d, "
                               "near %.2f, %.2f, %.2f): pin joints give a flat truss no sideways stiffness in 3D. "
                               "Add sideways bracing (out-of-plane members or supports), or check it as Beam / Frame "
                               "with Fixed supports." % (p, x, y, z))
    raise RuntimeError("The truss is a mechanism: with pin joints it can move without resistance "
                       "(largest movement at point %d, near %.2f, %.2f, %.2f). A truss needs triangulated "
                       "panels and enough supports. Use Beam / Frame for rigid joints, add diagonals, "
                       "or add supports" % (p, x, y, z))

def analyse_truss(c, wd, ccx):
    M = read_members(c)
    truss_mechanism_check(c, M)
    F6, qline = member_loads(c, M)
    for k in "DLW": lump_line_loads(F6[k], qline[k])
    secs = {}
    for m in M: secs.setdefault(m["sec"], []).append(m)
    blocks, sblocks, eid = [], [], 1
    for si, (sname, ms) in enumerate(secs.items()):
        s = "*ELEMENT, TYPE=T3D2, ELSET=E%d\n" % si
        for m in ms: s += "%d, %d, %d\n" % (eid, m["a"] + 1, m["b"] + 1); eid += 1
        blocks.append(s); sblocks.append("*SOLID SECTION, ELSET=E%d, MATERIAL=MAT\n%.6E\n" % (si, ms[0]["sp"]["A"]))
    U, R, Fapp = {}, {}, {}
    for k in "DLW":
        Fapp[k] = F6[k][:, :3].sum(0)
        if not np.any(F6[k]): U[k] = np.zeros((c.n, 3)); R[k] = np.zeros((c.n, 3)); continue
        d = os.path.join(wd, "truss_" + k); os.makedirs(d, exist_ok=True)
        inp = os.path.join(d, "job.inp"); write_job(inp, c, blocks, sblocks, F6[k][:, :3])
        U[k], _, RF = parse_frd(run_ccx(inp, ccx), c.n)
        R[k] = RF - F6[k][:, :3]          # CalculiX RF excludes loads applied on the support point itself
    store_reactions(c, R, Fapp)
    Nk = {k: np.array([m["sp"]["A"] * c.mat["E"] / m["L"] * float((U[k][m["b"]] - U[k][m["a"]]) @ m["e"]) for m in M]) for k in "DLW"}
    c.hasL, c.hasW = bool(np.any(F6["L"])), c.wind_total > 0
    _envelope_members(c, M, Nk, float(_ev(c.node, "buckling_k", 1.0)))
    c.alpha = []
    if c.stab_check:
        for tag, t in stability_combos(c, c.hasL, c.hasW):
            c.alpha.append((tag, truss_alpha(c, M, t[0] * Nk["D"] + t[1] * Nk["L"] + t[2] * Nk["W"])))
    stability_verdict(c)
    for m in M: m["util"] *= c.amp
    return M, U

def analyse_beam(c, wd, ccx):
    M = read_members(c)
    F6, qline = member_loads(c, M)
    nseg = max(int(_ev(c.node, "beam_segments", 4)), 1)
    FB = frame_build(c, M, nseg)
    U, R, Ek, Fapp = {}, {}, {}, {}
    for k in "DLW":
        U[k], R[k], Ek[k], Fapp[k] = frame_case(c, FB, M, F6[k], qline[k])
    store_reactions(c, R, Fapp)
    c.hasL = bool(np.any(F6["L"])) or bool(qline["L"]); c.hasW = c.wind_total > 0
    beam = {k: Ek[k].reshape(len(M), nseg, 12) for k in "DLW"}
    _envelope_members(c, M, None, float(_ev(c.node, "buckling_k", 1.0)), beam)
    c.alpha = []
    if c.stab_check:
        for tag, t in stability_combos(c, c.hasL, c.hasW):
            c.alpha.append((tag, frame_alpha(FB, t[0] * Ek["D"] + t[1] * Ek["L"] + t[2] * Ek["W"])))
    stability_verdict(c)
    for m in M: m["util"] *= c.amp
    return M, U

def _faces(geo):
    F = []
    for pr in geo.prims():
        ids = [v.point().number() for v in pr.vertices()]
        if len(ids) >= 3: F.append(ids)
    return F

def _face_area_normal(V, f):
    P = V[f]; n = np.zeros(3)
    for i in range(1, len(f) - 1): n += np.cross(P[i] - P[0], P[i + 1] - P[0])
    a = np.linalg.norm(n) / 2
    return a, (-n / (2 * a) if a > 0 else n)          # minus: Houdini's front face is wound clockwise

def surface_loads(c, faces, open_surface, add):
    """Area loads and wind per face; add(case, face, total_force_vector) distributes them to nodes."""
    extra = float(_ev(c.node, "extra_dead", 0.0)); q_live = float(_ev(c.node, "area_load", 0.0))
    lpset = set(c.load_pts)
    cp = float(_ev(c.node, "wind_cf", 0.8))
    c.area = 0.0
    for f in faces:
        a, nrm = _face_area_normal(c.V, f)
        cosg = float(nrm @ -c.gdir)
        if lpset: loaded = all(i in lpset for i in f)
        else: loaded = (abs(cosg) > 0.5) if open_surface else (cosg > 0.5)
        if loaded and (extra or q_live):
            ap = a * abs(cosg); c.area += ap
            if extra: add("D", f, extra * GRAV * ap * c.gdir)
            if q_live: add("L", f, q_live * 1000.0 * ap * c.gdir)
        if c.wind_v > 0:
            cw = float(nrm @ c.wdir)
            if open_surface: cw = -abs(cw)
            if cw < 0:
                fw = qp_at(c, c.V[f].mean(0)) * cp * a * (-cw); c.wind_total += fw
                add("W", f, fw * c.wdir)

def _orient_faces(c, raw):
    """Make neighbouring faces agree (each shared edge traversed in opposite directions) and turn closed
    surfaces outward. Inconsistent normals otherwise stiffen CalculiX shells and misplace area loads."""
    owners = {}
    for k, (f, _) in enumerate(raw):
        for i in range(len(f)):
            owners.setdefault(tuple(sorted((f[i], f[(i + 1) % len(f)]))), []).append(k)
    def dir_of(f, a, b):
        for i in range(len(f)):
            if f[i] == a and f[(i + 1) % len(f)] == b: return 1
            if f[i] == b and f[(i + 1) % len(f)] == a: return -1
        return 0
    seen = [False] * len(raw); fixed_n = 0; bad = 0
    for s0 in range(len(raw)):
        if seen[s0]: continue
        seen[s0] = True; comp = [s0]; stack = [s0]; flips = []
        while stack:
            k = stack.pop(); f = raw[k][0]
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                sh = owners[tuple(sorted((a, b)))]
                if len(sh) != 2: continue                      # boundary or non-manifold edge
                j = sh[0] if sh[1] == k else sh[1]
                same = dir_of(raw[j][0], a, b) == 1
                if seen[j]:
                    if same: bad += 1
                    continue
                if same: raw[j][0] = raw[j][0][::-1]; flips.append(j)
                seen[j] = True; comp.append(j); stack.append(j)
        if len(flips) * 2 > len(comp):                         # keep the majority's orientation
            for k in comp: raw[k][0] = raw[k][0][::-1]
            fixed_n += len(comp) - len(flips)
        else:
            fixed_n += len(flips)
        closed = all(len(owners[tuple(sorted((raw[k][0][i], raw[k][0][(i + 1) % len(raw[k][0])])))]) == 2
                     for k in comp for i in range(len(raw[k][0])))
        if closed:                                             # signed volume: outward in Houdini's convention
            vol = 0.0
            for k in comp:
                f = raw[k][0]; P = c.V[f]
                for i in range(1, len(f) - 1): vol += float(P[0] @ np.cross(P[i], P[i + 1]))
            if vol > 0:
                for k in comp: raw[k][0] = raw[k][0][::-1]
    if fixed_n: c.info.append("%d faces had normals opposite to their neighbours and were re-oriented automatically"
                              % fixed_n)
    if bad: c.warn.append("the surface cannot be oriented consistently (non-orientable or non-manifold mesh) - "
                          "results near those edges may be wrong; clean the mesh")

def analyse_shell(c, wd, ccx):
    """Quadratic shells: quads -> S8R, triangles -> S6 (mid-edge nodes added); accurate in bending on coarse meshes."""
    geo = c.geo
    t = float(_ev(c.node, "thickness_mm", 10.0)) / 1000.0
    has_t = geo.findPrimAttrib("thickness_mm") is not None
    raw, ndeg = [], 0
    amin = 1e-12 * max(float(np.ptp(c.V, axis=0).max()), 1e-6) ** 2
    for pr in geo.prims():
        f0 = [v.point().number() for v in pr.vertices()]
        if len(f0) < 3: continue
        f = [q for k, q in enumerate(f0) if q != f0[k - 1]]            # repeated corners collapse
        if len(set(f)) < 3 or _face_area_normal(c.V, f)[0] <= amin:
            ndeg += 1; continue
        tp = t
        if has_t:
            tv = float(pr.attribValue("thickness_mm"))
            if tv > 0: tp = tv / 1000.0
        raw.append([f, tp])
    if ndeg: c.warn.append("%d degenerate faces (zero area or repeated corners) were skipped - clean the mesh "
                           "(Clean SOP / Fuse SOP)" % ndeg)
    _orient_faces(c, raw)
    faces0, faces, tf = [], [], []
    for f, tp in raw:
        faces0.append(f)
        if len(f) <= 4: faces.append(f); tf.append(tp)
        else:
            for k in range(1, len(f) - 1): faces.append([f[0], f[k], f[k + 1]]); tf.append(tp)
    if not faces0: raise RuntimeError("SHELL needs polygons.")
    ngon = sum(1 for f in faces0 if len(f) > 4)
    if ngon: c.warn.append("%d n-gons were fan-triangulated - remesh to quads/triangles for a cleaner result" % ngon)
    perf = float(_ev(c.node, "perforation_pct", 0.0)) / 100.0
    V = list(c.V); mid = {}
    def midnode(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid: V.append((c.V[a] + c.V[b]) / 2.0); mid[k] = len(V) - 1
        return mid[k]
    fm = [[midnode(f[i], f[(i + 1) % len(f)]) for i in range(len(f))] for f in faces]
    c.faces0 = faces0
    nall = len(V); Vfull = np.array(V)
    fidx = {tuple(f): k for k, f in enumerate(faces)}
    F = {k: np.zeros((nall, 3)) for k in "DLW"}
    def add(case, f, vec):                     # consistent nodal loads of a uniform traction
        ms = fm[fidx[tuple(f)]]
        if len(f) == 4:
            for i in f: F[case][i] += -vec / 12.0
            for i in ms: F[case][i] += vec / 3.0
        else:
            for i in ms: F[case][i] += vec / 3.0
    edges = {}
    for f in faces0:
        for i in range(len(f)):
            e = tuple(sorted((f[i], f[(i + 1) % len(f)]))); edges[e] = edges.get(e, 0) + 1
    open_surface = any(v == 1 for v in edges.values())
    surface_loads(c, faces, open_surface, add)
    c.self_kg = 0.0
    for f, tp in zip(faces, tf):
        a, _ = _face_area_normal(c.V, f)
        c.self_kg += a * tp * c.mat["rho"] * (1 - perf)
        add("D", f, a * tp * c.mat["rho"] * (1 - perf) * GRAV * c.gdir)
    Fc = {k: np.zeros((c.n, 6)) for k in "DLW"}
    cand = c.load_pts if c.load_pts else sorted({i for f in faces for i in f})
    c.obj_info = apply_load_objects(c, Fc["L"], cand) if c.objs else []
    c.force_sum = apply_force_attrib(c, Fc["L"])
    F["L"][:c.n] += Fc["L"][:, :3]
    blocks, sblocks, eid = [], [], 1
    tkeys = sorted({round(tp, 5) for tp in tf})
    for ti, tk in enumerate(tkeys):                     # one element set + shell section per thickness
        sel = [(f, m) for f, m, tp in zip(faces, fm, tf) if round(tp, 5) == tk]
        for typ, nn in (("S8R", 4), ("S6", 3)):
            part = [(f, m) for f, m in sel if len(f) == nn]
            if not part: continue
            s_ = "*ELEMENT, TYPE=%s, ELSET=ET%d\n" % (typ, ti)
            for f, m in part: s_ += "%d, %s\n" % (eid, ", ".join(str(x + 1) for x in list(f) + m)); eid += 1
            blocks.append(s_)
        sblocks.append("*SHELL SECTION, ELSET=ET%d, MATERIAL=MAT\n%.6E\n" % (ti, tk))
    c.t_range = (min(tf), max(tf))
    Eeff = c.mat["E"] * (1 - perf)
    save = (c.V, c.n, list(c.fixed), list(c.pinned), list(c.roller))
    for attr in ("fixed", "pinned", "roller"):
        s0 = set(getattr(c, attr))
        setattr(c, attr, list(s0) + [mi for (a, b), mi in mid.items() if a in s0 and b in s0])
    def lump(A):                                # mid-edge node values -> half to each corner
        out = np.array(A[:save[1]], dtype=float)
        for (a, b), mi in mid.items():
            out[a] += 0.5 * A[mi]; out[b] += 0.5 * A[mi]
        return out
    U, S, R, Fapp = {}, {}, {}, {}
    tol = max(0.75 * max(tf), 1e-6)            # thickest face: offset top/bottom nodes must map back
    try:
        for k in "DLW":
            Fapp[k] = F[k].sum(0)
            if not np.any(F[k]):
                U[k] = np.zeros((save[1], 3)); S[k] = [[] for _ in range(save[1])]; R[k] = np.zeros((save[1], 3)); continue
            c.V, c.n = Vfull, nall
            d = os.path.join(wd, "shell_" + k); os.makedirs(d, exist_ok=True)
            inp = os.path.join(d, "job.inp")
            write_job(inp, c, blocks, sblocks, F[k], E_override=Eeff)
            Uk, Sk, RFk = parse_frd(run_ccx(inp, ccx), nall, Vfull, tol)
            c.V, c.n = save[0], save[1]
            U[k], S[k] = Uk[:c.n], Sk[:c.n]
            R[k] = lump(RFk - F[k])
        c.V, c.n = save[0], save[1]
        store_reactions(c, R, Fapp)
        c.perf = perf; c.thick = t
        c.hasL, c.hasW = bool(np.any(F["L"])), c.wind_total > 0
        c.alpha = []
        if c.stab_check:
            for tag, tt in stability_combos(c, c.hasL, c.hasW):
                Fb = tt[0] * F["D"] + tt[1] * F["L"] + tt[2] * F["W"]
                c.V, c.n = Vfull, nall
                try: a = ccx_buckle(c, wd, ccx, blocks, sblocks, Fb, "shell_" + tag, E_override=Eeff)
                except Exception: a = None
                c.V, c.n = save[0], save[1]
                c.alpha.append((tag, a))
    finally:
        c.V, c.n, c.fixed, c.pinned, c.roller = save
    vals = [a for _, a in c.alpha if a is not None]
    c.alpha_min = min(vals) if vals else None
    c.knock = float(_ev(c.node, "shell_knockdown", 0.2))
    c.amp = 1.0
    c.stab_fail = c.alpha_min is not None and c.alpha_min * c.knock < 1.0
    res, U = combine_continuum(c, U, S)
    c.edge_util = line_support_extrapolation(c, res["util"])
    if c.edge_util and c.span > 0:
        sup = set(c.sup_nodes); Ls = []
        for f in faces0:
            if any(i in sup for i in f):
                Ls += [float(np.linalg.norm(c.V[f[i]] - c.V[f[(i + 1) % len(f)]])) for i in range(len(f))]
        if Ls and np.mean(Ls) > c.span / 15.0:
            c.warn.append("mesh near the supports is coarse (%.2f m elements, span %.1f m): edge stresses may be under-predicted - use at least 15-20 elements across the span" % (np.mean(Ls), c.span))
    return res, U

def line_support_extrapolation(c, util):
    """Stress at line supports (e.g. clamped edges) is under-predicted at the support node itself.
    Extrapolate linearly from the two nearest interior rows. Returns {support node: util}."""
    nb = {}
    for f in c.faces0:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    sup = set(c.sup_nodes); out = {}
    for s in sup:
        if sum(1 for q in nb.get(s, ()) if q in sup) < 2: continue          # point support: singular, skip
        best = None
        for n1 in nb.get(s, ()):
            if n1 in sup: continue
            d1 = c.V[n1] - c.V[s]; L1 = np.linalg.norm(d1)
            if L1 <= 0: continue
            cands = []
            for n2 in nb.get(n1, ()):
                if n2 in sup or n2 == s: continue
                d2 = c.V[n2] - c.V[n1]; L2 = np.linalg.norm(d2)
                if L2 > 0 and float(d1 @ d2) / (L1 * L2) > 0.9: cands.append((n2, L2))
            if not cands: continue
            n2, L2 = cands[0]
            v = util[n1] + (util[n1] - util[n2]) * L1 / L2
            v = max(v, util[n1])
            best = v if best is None else max(best, v)
        if best is not None: out[s] = float(best)
    return out

def analyse_solid(c, wd, ccx):
    geo = c.geo
    tets = []
    for pr in geo.prims():
        ids = [v.point().number() for v in pr.vertices()]
        if len(ids) == 4 and pr.type().name() == "Tetrahedron": tets.append(ids)
    if not tets:
        raise RuntimeError("SOLID needs a tetrahedral mesh. Put a Tet Conform SOP (Houdini 19.5+) "
                           "or a Tetrahedralize SOP (Houdini 19.0) before this node.")
    V = list(c.V); mid = {}
    def midnode(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid: V.append((c.V[a] + c.V[b]) / 2.0); mid[k] = len(V) - 1
        return mid[k]
    elems = []
    for t in tets:
        a, b, cc, d = t
        vol = np.dot(np.cross(c.V[b] - c.V[a], c.V[cc] - c.V[a]), c.V[d] - c.V[a])
        if vol < 0: b, cc = cc, b
        elems.append([a, b, cc, d, midnode(a, b), midnode(b, cc), midnode(cc, a), midnode(a, d), midnode(b, d), midnode(cc, d)])
    nall = len(V); Vfull = np.array(V)
    fcount, tet_of = {}, {}
    for t in tets:
        for f in ((t[0], t[1], t[2]), (t[0], t[1], t[3]), (t[0], t[2], t[3]), (t[1], t[2], t[3])):
            k = tuple(sorted(f)); fcount[k] = fcount.get(k, 0) + 1; tet_of[k] = t
    surf = []
    for k, cnt in fcount.items():
        if cnt != 1: continue
        f = list(k); t = tet_of[k]; opp = [x for x in t if x not in k][0]
        a_, nrm = _face_area_normal(c.V, f)
        if nrm @ (c.V[f].mean(0) - c.V[opp]) < 0: f = [f[0], f[2], f[1]]; nrm = -nrm
        surf.append((f, a_, nrm, [mid[tuple(sorted((f[0], f[1])))], mid[tuple(sorted((f[1], f[2])))], mid[tuple(sorted((f[2], f[0])))]]))
    F = {k: np.zeros((nall, 3)) for k in "DLW"}
    def face_force(case, face, vec):          # uniform traction on a 6-node triangle -> 1/3 to each mid-edge node
        for m_ in face[3]: F[case][m_] += vec / 3.0
    vol = 0.0
    for e in elems:                           # consistent C3D10 body load (corners -1/20, mid-edges +1/5)
        v6 = abs(np.dot(np.cross(Vfull[e[1]] - Vfull[e[0]], Vfull[e[2]] - Vfull[e[0]]), Vfull[e[3]] - Vfull[e[0]])) / 6.0
        vol += v6; W = v6 * c.mat["rho"] * GRAV
        for i in e[:4]: F["D"][i] += (-W / 20.0) * c.gdir
        for i in e[4:]: F["D"][i] += (W / 5.0) * c.gdir
    c.self_kg = vol * c.mat["rho"]
    lpset = set(c.load_pts)
    def loaded(face):
        if lpset: return all(i in lpset for i in face[0])
        return float(face[2] @ -c.gdir) > 0.5
    extra = float(_ev(c.node, "extra_dead", 0.0)); q_live = float(_ev(c.node, "area_load", 0.0))
    c.area = 0.0
    load_faces = [f for f in surf if loaded(f)]
    for f in load_faces:
        ap = f[1] * abs(float(f[2] @ c.gdir)); c.area += ap
        if extra: face_force("D", f, extra * GRAV * ap * c.gdir)
        if q_live: face_force("L", f, q_live * 1000.0 * ap * c.gdir)
    c.obj_info = []
    for o in c.objs:
        ph = o["pos"] - (o["pos"] @ c.gdir) * c.gdir
        sel = []
        for f in (load_faces or surf):
            cen = c.V[f[0]].mean(0); ch = cen - (cen @ c.gdir) * c.gdir
            if np.linalg.norm(ch - ph) <= o["r"]: sel.append(f)
        if not sel:
            sel = [min(load_faces or surf, key=lambda f: np.linalg.norm(c.V[f[0]].mean(0) - o["pos"]))]
        atot = sum(f[1] * max(abs(float(f[2] @ c.gdir)), 1e-6) for f in sel)
        for f in sel:
            face_force("L", f, o["mass"] * GRAV * (f[1] * max(abs(float(f[2] @ c.gdir)), 1e-6) / atot) * c.gdir)
        c.obj_info.append((o, len(sel)))
    if geo.findPointAttrib("force") is not None:
        vals = np.array(geo.pointFloatAttribValues("force")).reshape(-1, 3); F["L"][:c.n] += vals; c.force_sum = float(np.abs(vals).sum())
    else:
        c.force_sum = 0.0
    cp = float(_ev(c.node, "wind_cf", 0.8))
    if c.wind_v > 0:
        for f in surf:
            cw = float(f[2] @ c.wdir)
            if cw < 0:
                fw = qp_at(c, c.V[f[0]].mean(0)) * cp * f[1] * (-cw); c.wind_total += fw; face_force("W", f, fw * c.wdir)
    s_ = "*ELEMENT, TYPE=C3D10, ELSET=EALL\n"
    for i, e in enumerate(elems): s_ += "%d, %s\n" % (i + 1, ", ".join(str(x + 1) for x in e))
    blocks = [s_]; sblocks = ["*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"]
    # supported faces: also restrain the mid-edge nodes between two supported corners
    save = (c.V, c.n, list(c.fixed), list(c.pinned), list(c.roller))
    for attr in ("fixed", "pinned", "roller"):
        s0 = set(getattr(c, attr))
        setattr(c, attr, list(s0) + [mi for (a, b), mi in mid.items() if a in s0 and b in s0])
    all_sup = sorted(set(c.fixed) | set(c.pinned) | set(c.roller))
    U, S, Rt, Fapp = {}, {}, {}, {}
    Rsup = {}
    for k in "DLW":
        Fapp[k] = F[k].sum(0)
        if not np.any(F[k]):
            U[k] = np.zeros((save[1], 3)); S[k] = [[] for _ in range(save[1])]; Rt[k] = np.zeros(3); Rsup[k] = np.zeros((len(save[2]) + len(save[3]) + len(save[4]), 3)); continue
        c.V, c.n = Vfull, nall
        d = os.path.join(wd, "solid_" + k); os.makedirs(d, exist_ok=True)
        inp = os.path.join(d, "job.inp"); write_job(inp, c, blocks, sblocks, F[k])
        Uk, Sk, RFk = parse_frd(run_ccx(inp, ccx), nall)
        c.V, c.n = save[0], save[1]
        U[k], S[k] = Uk[:c.n], Sk[:c.n]
        Rt[k] = RFk[all_sup].sum(0) - F[k][all_sup].sum(0)
    c.V, c.n, c.fixed, c.pinned, c.roller = save
    c.Rsup, c.Rtot, c.Fapp = None, {}, {}
    for k in "DLW":
        tot = Rt[k]
        if float(tot @ Fapp[k]) > 0: tot = -tot
        c.Rtot[k] = tot; c.Fapp[k] = Fapp[k]
    c.hasL, c.hasW = bool(np.any(F["L"])), c.wind_total > 0
    c.alpha = []; c.alpha_min = None; c.amp = 1.0; c.stab_fail = False
    return combine_continuum(c, U, S)

def _principal(rows):
    T = np.zeros((len(rows), 3, 3))
    sxx, syy, szz, sxy, syz, szx = rows.T
    T[:, 0, 0] = sxx; T[:, 1, 1] = syy; T[:, 2, 2] = szz
    T[:, 0, 1] = T[:, 1, 0] = sxy; T[:, 1, 2] = T[:, 2, 1] = syz; T[:, 0, 2] = T[:, 2, 0] = szx
    ev = np.linalg.eigvalsh(T)
    vm = np.sqrt(0.5 * ((ev[:, 0] - ev[:, 1]) ** 2 + (ev[:, 1] - ev[:, 2]) ** 2 + (ev[:, 2] - ev[:, 0]) ** 2))
    return vm, ev[:, 2], ev[:, 0]

def combine_continuum(c, U, S):
    n = c.n; m = c.mat
    c.combos = make_combos(c, c.hasL, c.hasW)
    flat = {}
    for k in "DLW":
        own = [i for i, L in enumerate(S[k]) for _ in L]
        rows = [s for L in S[k] for s in L]
        flat[k] = (np.array(own, int), np.array(rows, float).reshape(-1, 6))
    solved = [k for k in "DLW" if len(flat[k][0])]
    if not solved: raise RuntimeError("No stress results were returned by the solver.")
    ref = flat[solved[0]][0]
    if not all(np.array_equal(flat[k][0], ref) for k in solved):     # different layouts: average per node
        for k in solved:
            own, rows = flat[k]; acc = np.zeros((n, 6)); cnt = np.zeros(n)
            np.add.at(acc, own, rows); np.add.at(cnt, own, 1)
            cnt[cnt == 0] = 1; flat[k] = (np.arange(n), acc / cnt[:, None])
        ref = np.arange(n)
    Rk = {k: (flat[k][1] if k in solved else np.zeros((len(ref), 6))) for k in "DLW"}
    have = np.zeros(n, bool); have[ref] = True
    env_u = np.zeros(n); env_c = np.zeros(n, int); env_vm = np.zeros(n); env_p1 = np.zeros(n); env_p3 = np.zeros(n)
    for ci, t in enumerate(c.combos):
        vm, p1, p3 = _principal(t[0] * Rk["D"] + t[1] * Rk["L"] + t[2] * Rk["W"])
        vmn = np.zeros(n); np.maximum.at(vmn, ref, vm)
        p1n = np.full(n, -np.inf); np.maximum.at(p1n, ref, p1); p1n[~have] = 0.0
        p3n = np.full(n, np.inf); np.minimum.at(p3n, ref, p3); p3n[~have] = 0.0
        util = np.maximum(p1n / m["f_t"], -p3n / m["f_c"]) if m["kind"] == "concrete" else vmn / m["f_b"]
        better = util > env_u
        env_u[better] = util[better]; env_c[better] = ci
        env_vm = np.maximum(env_vm, vmn); env_p1 = np.maximum(env_p1, p1n); env_p3 = np.minimum(env_p3, p3n)
    env_u[~have] = 0.0
    return dict(vm=env_vm, p1=env_p1, p3=env_p3, util=env_u, have=have, combo=env_c), U

# ---------------------------------------------------------------- main ------------------------
def run(node, geo, workdir="hardhat_job", ccx=CCX_DEFAULT):
    hou = __import__("hou")
    c = read_context(node, geo)
    c.objs = load_objects(c)
    wind_setup(c)
    c.Rsup = None; c.alpha = []; c.alpha_min = None; c.amp = 1.0; c.stab_fail = False
    os.makedirs(workdir, exist_ok=True)
    t = c.type
    if t in (0, 1) and any(len(p.vertices()) != 2 for p in geo.prims()):
        raise RuntimeError("%s expects 2-point line members. This geometry has polygons - choose SHELL or SOLID." % TYPE_NAMES[t])
    check_connectivity(c)
    _stage("Solving %s" % TYPE_NAMES[t], 0.2)
    if t == 0:   M, U = analyse_truss(c, workdir, ccx); res = None
    elif t == 1: M, U = analyse_beam(c, workdir, ccx); res = None
    elif t == 2: res, U = analyse_shell(c, workdir, ccx); M = None
    else:        res, U = analyse_solid(c, workdir, ccx); M = None
    _stage("Writing results", 0.9)
    comb = lambda tt: tt[0] * U["D"] + tt[1] * U["L"] + tt[2] * U["W"]
    U_live = U["L"]
    U_sls = comb((1.0, 1.0, c.psiW))                                   # characteristic, live leading (display)
    sway_cases = [comb((1.0, c.psiL, 1.0))] + ([comb((1.0, c.psiL, -1.0))] if c.wind_both else [])
    big = max(float(np.linalg.norm(comb(tt), axis=1).max()) for tt in c.combos) if c.n else 0.0
    if big > max(c.span, c.height, 1.0) / 5:
        c.warn.append("EXTREME DEFLECTION: far too flexible or unstable - check supports, connections and layout")
    # ---- write results onto geometry
    if M is not None:
        for nm, d in (("util", 0.0), ("N_kN", 0.0), ("M_kNm", 0.0), ("V_kN", 0.0)):
            if geo.findPrimAttrib(nm) is None: geo.addAttrib(hou.attribType.Prim, nm, d)
        if geo.findPrimAttrib("Cd") is None: geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
        for nm in ("mode", "combo"):
            if geo.findPrimAttrib(nm) is None: geo.addAttrib(hou.attribType.Prim, nm, "")
        for m in M:
            pr = m["prim"]
            pr.setAttribValue("util", float(m["util"])); pr.setAttribValue("N_kN", float(m["N"] / 1000))
            pr.setAttribValue("M_kNm", float(max(m["Ms"], m["Mw"]) / 1000)); pr.setAttribValue("V_kN", float(m["V"] / 1000))
            pr.setAttribValue("Cd", _color(m["util"])); pr.setAttribValue("mode", m["mode"]); pr.setAttribValue("combo", m["combo"])
    else:
        for nm in ("util", "stress_MPa"):
            if geo.findPointAttrib(nm) is None: geo.addAttrib(hou.attribType.Point, nm, 0.0)
        if geo.findPointAttrib("Cd") is None: geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
        for i, p in enumerate(c.pts):
            p.setAttribValue("util", float(res["util"][i])); p.setAttribValue("stress_MPa", float(res["vm"][i] / 1e6))
            p.setAttribValue("Cd", _color(float(res["util"][i])))
    if geo.findPointAttrib("disp") is None: geo.addAttrib(hou.attribType.Point, "disp", 0.0)
    dsc = float(_ev(node, "defl_scale", 20.0))
    dm = np.linalg.norm(U_sls, axis=1)
    for i, p in enumerate(c.pts):
        p.setAttribValue("disp", float(dm[i])); p.setPosition(hou.Vector3(*(c.V0[i] + U_sls[i] * dsc / c.us)))
    report, short, ok = build_report(c, M, res, U, U_live, U_sls, sway_cases)
    for nm, val in (("fea_report", report), ("fea_result", short)):
        if geo.findGlobalAttrib(nm) is None: geo.addAttrib(hou.attribType.Global, nm, "")
        geo.setGlobalAttribValue(nm, val)
    with open(os.path.join(workdir, "results_log.txt"), "a") as fh: fh.write(report + "\n\n")
    global LAST_WARN
    LAST_WARN = [w for w in c.warn if w]
    return report, short, ok

def _reaction_lines(c):
    L = []
    if not getattr(c, "Fapp", None): return L
    if c.type == 2:
        errs = [float(np.linalg.norm(c.Rtot[k] + c.Fapp[k])) / float(np.linalg.norm(c.Fapp[k])) for k in "DLW" if np.linalg.norm(c.Fapp[k]) > 0]
        if errs and max(errs) > 0.05:
            c.Rsup = None
            return ["   not reported: this CalculiX version does not return reliable support forces for",
                    "   rotation-restrained (Fixed) shell edges. Total reaction = total applied load.",
                    "   Use Pinned edges, or CalculiX 2.17+, to get per-support reactions and the uplift check."]
    for k, nm in (("D", "dead"), ("L", "live"), ("W", "wind")):
        fa = float(np.linalg.norm(c.Fapp[k]))
        if fa <= 0: continue
        err = float(np.linalg.norm(c.Rtot[k] + c.Fapp[k])) / fa * 100
        L.append("   Equilibrium (%s): applied %.1f kN, reactions %.1f kN  (error %.2f%%)" %
                 (nm, fa / 1000, float(np.linalg.norm(c.Rtot[k])) / 1000, err))
        if err > 5.0: c.Rsup = None
    if c.Rsup is None or not len(c.sup_nodes): return L
    up = -c.gdir
    best_down, best_up = (0.0, None, None), (0.0, None, None)
    for t in c.combos:
        Rc = t[0] * c.Rsup["D"] + t[1] * c.Rsup["L"] + t[2] * c.Rsup["W"]
        v = Rc @ up
        i = int(np.argmax(v)); j = int(np.argmin(v))
        if v[i] > best_down[0]: best_down = (float(v[i]), c.sup_nodes[i], t)
        if v[j] < best_up[0]: best_up = (float(v[j]), c.sup_nodes[j], t)
    if best_down[1] is not None:
        L.append("   Max support push : %.1f kN at point %d  (%s)" % (best_down[0] / 1000, best_down[1], combo_label(best_down[2])))
    if best_up[1] is not None and -best_up[0] > 1000.0:
        nup = 0
        for t in c.combos:
            v = (t[0] * c.Rsup["D"] + t[1] * c.Rsup["L"] + t[2] * c.Rsup["W"]) @ up
            nup = max(nup, int((v < -1000.0).sum()))
        L.append("   UPLIFT           : %.1f kN at point %d  (%s) - %d support(s) must be anchored"
                 % (-best_up[0] / 1000, best_up[1], combo_label(best_up[2]), nup))
    else:
        L.append("   Uplift           : none")
    return L

def build_report(c, M, res, U, U_live, U_sls, sway_cases):
    lim_div = float(_ev(c.node, "defl_limit", 250.0)); sway_div = float(_ev(c.node, "sway_limit", 300.0))
    sag_live = float(np.max(U_live @ c.gdir)) if c.n else 0.0
    sag_tot = float(np.max(U_sls @ c.gdir)) if c.n else 0.0
    wh = c.wdir - (c.wdir @ c.gdir) * c.gdir
    wh = wh / np.linalg.norm(wh) if np.linalg.norm(wh) > 0 else wh
    sway = max(float(np.abs(Us @ wh).max()) for Us in sway_cases) if np.linalg.norm(wh) > 0 and c.hasW else 0.0
    lim_sag = c.span / lim_div if c.span > 0 else float("inf")
    lim_sway = c.height / sway_div if c.height > 0 else float("inf")
    R = []; W = 78
    R.append("=" * W)
    R.append(" HARDHAT v%s - STRUCTURAL CHECK  |  %s  |  %s  |  %s" % (VERSION, TYPE_NAMES[c.type], c.node.parent().name(),
             datetime.datetime.now().strftime("%Y-%m-%d %H:%M")))
    R.append("=" * W)
    R.append(" Material  : %s   (E = %.1f GPa)" % (c.mat["label"], c.mat["E"] / 1e9))
    if c.type == 2 and getattr(c, "t_range", None):
        a_, b_ = c.t_range
        R.append(" Thickness : %s" % (("%.0f mm" % (a_ * 1000)) if abs(a_ - b_) < 1e-6 else ("%.0f - %.0f mm (prim attribute 'thickness_mm')" % (a_ * 1000, b_ * 1000))))
    R.append(" Model     : units %s  |  span %.1f m  |  height %.1f m  |  self-weight %.1f t  |  %d pts"
             % (c.unit_name, c.span, c.height, c.self_kg / 1000, c.n))
    sup = []
    if c.fixed: sup.append("fixed '%s' (%d)" % (c.fixed_name, len(c.fixed)))
    if c.pinned: sup.append("pinned '%s' (%d)" % (c.pinned_name, len(c.pinned)))
    if c.roller: sup.append("roller '%s' (%d, slides %s)" % (c.roller_name, len(c.roller), "XYZ"[c.roller_axis]))
    R.append(" Supports  : " + ",  ".join(sup))
    R.append(" LOADS (characteristic)")
    R.append("   Dead    : self-weight + extra %.0f kg/m2" % float(_ev(c.node, "extra_dead", 0.0)))
    if float(_ev(c.node, "area_load", 0.0)) or c.force_sum or c.obj_info:
        R.append("   Live    : area load %.2f kN/m2 on %.0f m2 (%s)%s" % (float(_ev(c.node, "area_load", 0.0)), c.area,
                 ("group '%s'" % c.load_name) if c.load_name else "upward-facing area", "" if not c.force_sum else "  + 'force' attribute %.1f kN" % (c.force_sum / 1000)))
    else:
        R.append("   Live    : none")
    for o, npts in c.obj_info:
        R.append("             %-14s %9s kg  r=%.2f m  on %d pts%s" % (o["name"][:14], format(int(o["mass"]), ","), o["r"], npts,
                 "  <- footprint smaller than mesh" if npts < 3 and c.type >= 2 else ("  (shared to nearest nodes)" if c.type < 2 and npts <= 4 else "")))
    if c.wind_v > 0:
        how = ("EN 1991-1-4, terrain %s, base %.0f m above ground" % (TERRAIN_NAMES[c.terrain], c.ground_h)) if c.wind_method == 0 else "basic 1/2 rho v^2"
        R.append("   Wind    : vb %.0f m/s along (%.1f, %.1f, %.1f), %s" % (c.wind_v, c.wdir[0], c.wdir[1], c.wdir[2], how))
        R.append("             peak pressure %.2f - %.2f kN/m2, cf %.2f -> total %.1f kN%s" % (c.q_min / 1000, c.q_max / 1000,
                 float(_ev(c.node, "wind_cf", 1.0)), c.wind_total / 1000, "  (checked both directions)" if c.wind_both else ""))
    else:
        R.append("   Wind    : none")
    R.append(" ULS       : EN 1990 (6.10) envelope of %d combinations  (gG %.2f, gQ %.2f, psi0 live %.1f, wind %.1f, dead favourable 1.0)"
             % (len(c.combos), c.gD, c.gL, c.psiL, c.psiW))
    R.append("-" * W)
    fails = 0; peak_sup = 0.0
    if M is not None:
        R.append(" MEMBER CHECKS (design)  max tension  max compr.  max moment  max shear   util")
        roles = []
        for m in M:
            if m["role"] not in roles: roles.append(m["role"])
        for r in roles:
            ms = [m for m in M if m["role"] == r]
            tmax = max([m["N"] for m in ms] + [0.0]) / 1000; cmax = min([m["N"] for m in ms] + [0.0]) / 1000
            mm = max(max(m["Ms"], m["Mw"]) for m in ms) / 1000; vv = max(m["V"] for m in ms) / 1000; u = max(m["util"] for m in ms)
            R.append("   %-17s %8.0f kN %8.0f kN %7.0f kNm %7.0f kN %5.0f%%  %s" % (r[:17], tmax, cmax, mm, vv, u * 100, "OK" if u <= 1 else "FAILS"))
        fails = sum(1 for m in M if m["util"] > 1)
        w = max(M, key=lambda m: m["util"])
        mid = 0.5 * (c.V0[w["a"]] + c.V0[w["b"]])
        R.append(" Governing : %s %s at (%.1f, %.1f, %.1f) - %s, util %.0f%%" % (w["role"], w["sec"], mid[0], mid[1], mid[2], w["mode"], w["util"] * 100))
        R.append("             combination %s%s" % (w["combo"], "  (lateral restraint assumed)" if w["restrained"] else ""))
        worst_u = w["util"]; worst_what = w["role"]
        if c.mat["kind"] == "concrete": c.info.append("concrete members checked as UNREINFORCED (cracking) - reinforcement is not designed")
    else:
        m = c.mat
        sup = np.zeros(c.n, bool); sup[c.sup_nodes] = True
        have = res["have"] & ~sup
        if not have.any(): have = res["have"]
        peak_sup = float(res["util"][res["have"] & sup].max()) if (res["have"] & sup).any() else 0.0
        R.append(" STRESS CHECKS (design envelope, support nodes reported separately)")
        if m["kind"] == "concrete":
            R.append("   Max tension (principal)     : %.2f MPa  (cracking at %.1f MPa)" % (res["p1"][have].max() / 1e6, m["f_t"] / 1e6))
            R.append("   Max compression (principal) : %.2f MPa  (design limit %.1f MPa)" % (-res["p3"][have].min() / 1e6, m["f_c"] / 1e6))
            cr = int((res["p1"][have] > m["f_t"]).sum())
            if cr: R.append("   -> concrete CRACKS at %d nodes: needs reinforcement there (not designed here)" % cr)
        else:
            R.append("   Max von Mises stress : %.1f MPa   (design strength %.0f MPa)" % (res["vm"][have].max() / 1e6, m["f_b"] / 1e6))
        if c.type == 2 and c.perf > 0:
            R.append("   Perforation %.1f%%: stiffness reduced; stress at hole edges may be ~3x higher (not modelled)" % (c.perf * 100))
        worst_u = float(res["util"][have].max()); fails = int((res["util"][have] > 1).sum()); worst_what = "nodes"
        gi = int(np.argmax(np.where(have, res["util"], -1)))
        R.append("   Max utilisation      : %.0f%%  (%d nodes over 100%%)  at point %d, %s" % (worst_u * 100, fails, gi, combo_label(c.combos[res["combo"][gi]])))
        eu = getattr(c, "edge_util", None) if c.type == 2 else None
        if eu:
            ps = max(eu, key=eu.get)
            R.append("   At line supports     : %.0f%%  at point %d  (extrapolated to the support line - included in the verdict)" % (eu[ps] * 100, ps))
            if eu[ps] > worst_u: worst_u = eu[ps]; worst_what = "support line"
            fails += sum(1 for v in eu.values() if v > 1.0)
            pt_sup = [i for i in c.sup_nodes if i not in eu and res["have"][i]]
            peak_sup = float(res["util"][pt_sup].max()) if pt_sup else 0.0
        R.append("   Peak at point supports: %.0f%%%s" % (peak_sup * 100, "  <- singular point: refine the mesh / model the real support detail" if peak_sup > 1 else "")
                 if c.type == 2 else
                 "   Peak at supports     : %.0f%%%s" % (peak_sup * 100, "  <- above capacity: refine the mesh / model the real support detail" if peak_sup > 1 else ""))
    R.append("-" * W)
    R.append(" STABILITY")
    if not c.stab_check:
        R.append("   not checked (switched off)")
    elif c.type == 3:
        R.append("   not checked for solids (massive bodies rarely buckle)")
    elif c.alpha_min is None:
        R.append("   buckling factor could not be computed%s" % ("" if c.alpha else ""))
    elif c.type == 2:
        a_txt = ", ".join("%s %.1f" % (tg, a) for tg, a in c.alpha if a is not None)
        R.append("   Linear buckling factor alpha_cr : %s" % a_txt)
        R.append("   x imperfection knockdown %.2f  -> %.2f  (needs >= 1.0)  %s" % (c.knock, c.alpha_min * c.knock, "FAILS - shell buckles" if c.stab_fail else "OK"))
    else:
        a_txt = ", ".join("%s %s" % (tg, ("%.1f" % a) if a not in (None, float("inf")) else "no compression") for tg, a in c.alpha)
        R.append("   Elastic critical factor alpha_cr : %s" % a_txt)
        if c.stab_fail and c.alpha_min < 0.1:
            R.append("   alpha_cr ~ 0: UNSTABLE - the structure can move almost without resistance")
            R.append("   (it can roll over, tip or swing sideways): add bracing, Fixed supports or more supports")
        elif c.stab_fail: R.append("   alpha_cr < 3: UNSTABLE - far too slender, second-order effects dominate")
        elif c.amp > 1.0: R.append("   alpha_cr < 10: second-order effects included - all utilisations x %.2f" % c.amp)
        else: R.append("   alpha_cr >= 10: first-order analysis is adequate (EN 1993-1-1 5.2.1)")
    R.append("-" * W)
    R.append(" DEFLECTION (service, characteristic)")
    R.append("   Sag under live load : %.1f mm   limit span/%.0f = %s" % (sag_live * 1000, lim_div, ("%.0f mm" % (lim_sag * 1000)) if lim_sag != float("inf") else "n/a"))
    R.append("   Total sag           : %.1f mm" % (sag_tot * 1000))
    if c.mat["kind"] == "timber":
        fin = float(np.max((U["D"] * 1.6 + U["L"] * 1.18) @ c.gdir))
        R.append("   Final sag with creep: %.1f mm  (kdef 0.6, psi2 0.3)" % (fin * 1000))
    R.append("   Sway under wind     : %.1f mm   limit height/%.0f = %s" % (sway * 1000, sway_div, ("%.0f mm" % (lim_sway * 1000)) if lim_sway != float("inf") else "n/a"))
    defl_ok = sag_live <= lim_sag and sway <= lim_sway
    R.append("-" * W)
    R.append(" SUPPORT REACTIONS")
    R.extend(_reaction_lines(c) or ["   not available"])
    R.append("-" * W)
    unstable = any("EXTREME" in w for w in c.warn)
    if fails: overall = "FAILS - %d %s over capacity" % (fails, "members" if M is not None else "nodes")
    elif c.stab_fail: overall = "FAILS - buckling / instability"
    elif unstable: overall = "UNSTABLE / FAR TOO FLEXIBLE - check supports"
    elif peak_sup > 1.0: overall = "HOLDS AWAY FROM SUPPORTS - check support regions"
    elif not defl_ok: overall = "HOLDS, BUT TOO FLEXIBLE"
    else: overall = "HOLDS - strength, stability and deflection OK"
    R.append(" OVERALL   : " + overall)
    for w in c.warn + getattr(c, "info", []):
        if w: R.append(" NOTE      : " + w)
    R.append(" Method    : linear-elastic static FE, design-stage check - NOT a certified structural design.")
    R.append(" Not covered: " + NOT_COVERED + ".")
    R.append("=" * W)
    head = overall.split(" - ")[0] + (" (buckling)" if c.stab_fail and not fails else "")
    short = "%s | max util %.0f%% (%s) | live sag %.0f mm" % (head, worst_u * 100, worst_what, sag_live * 1000)
    return "\n".join(R), short, overall.startswith("HOLDS - ")


def _ccx_exec(job_path, ccx_bin="ccx", dll_dirs=None):
    """
    dll_dirs : list of folders to prepend to PATH so the solver can find its
    runtime DLLs. For bConverged on Windows this is the 'bin' folder next to
    'ccx', which holds libgfortran/libgomp/libquadmath/etc. Without it, ccx.exe
    crashes instantly with Windows error 0xC0000135 (DLL not found).
    """
    job = os.path.splitext(job_path)[0]
    env = os.environ.copy()

    # auto-guess the bConverged bin folder from the ccx path if not given
    if dll_dirs is None:
        dll_dirs = []
        ccx_dir = os.path.dirname(os.path.abspath(ccx_bin)) if os.path.sep in ccx_bin else ""
        if ccx_dir:
            # .../CalculiX/ccx/ccx.exe  ->  .../CalculiX/bin
            sibling_bin = os.path.join(os.path.dirname(ccx_dir), "bin")
            if os.path.isdir(sibling_bin):
                dll_dirs.append(sibling_bin)
            # also try a 'bin' right next to the exe
            local_bin = os.path.join(ccx_dir, "bin")
            if os.path.isdir(local_bin):
                dll_dirs.append(local_bin)

    if dll_dirs:
        env["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + env.get("PATH", "")

    jobname = os.path.basename(job)
    workdir = os.path.dirname(job_path) or "."
    frd = job + ".frd"

    # clean stale results so we can detect a fresh successful run
    for ext in (".frd", ".sta", ".dat"):
        try: os.remove(job + ext)
        except OSError: pass

    is_bat = ccx_bin.lower().endswith((".bat", ".cmd"))
    if is_bat:
        # batch launchers must go through the shell on Windows.
        # quote paths in case of spaces.
        cmd = f'"{ccx_bin}" "{jobname}"'
        res = subprocess.run(cmd, cwd=workdir, capture_output=True,
                             text=True, env=env, shell=True)
    else:
        res = subprocess.run([ccx_bin, jobname], cwd=workdir,
                             capture_output=True, text=True, env=env)

    # success = a non-empty .frd was produced (some launchers swallow stdout)
    ok = os.path.exists(frd) and os.path.getsize(frd) > 0
    if not ok:
        ok = ("Job finished" in (res.stdout or "")) and os.path.exists(frd)

    if not ok and not (res.stdout or "").strip() and not (res.stderr or "").strip():
        log = f"[no solver output; returncode={res.returncode}]"
    else:
        log = (res.stdout or "") + ("\n[STDERR]\n" + res.stderr if res.stderr else "")
    return ok, log, frd



# ======================= HDA glue =======================
import subprocess, shutil, glob, tempfile

CCX_CANDIDATES = [
    r"C:/Program Files (x86)/bConverged/CalculiX/bin/ccx.bat",
    r"C:/Program Files/bConverged/CalculiX/bin/ccx.bat",
    r"C:/Program Files*/bConverged/CalculiX/ccx/ccx*.exe",
    r"C:/CalculiX/ccx*.exe", r"C:/CalculiX/bin/ccx*.exe", r"C:/CalculiX*/ccx*.exe",
    r"/usr/bin/ccx", r"/usr/local/bin/ccx", r"/opt/homebrew/bin/ccx",
]
NO_CCX = ("CalculiX solver not found.\n"
          "TRUSS, SHELL and SOLID need the free CalculiX solver (BEAM / FRAME works without it).\n"
          "1) Install it (Windows: bConverged CalculiX, or any ccx.exe build)\n"
          "2) Point 'CalculiX executable' on the Solver tab to ccx.exe / ccx.bat\n"
          "3) Press 'Check CalculiX'.")

def find_ccx(user=""):
    user = (user or "").strip()
    if user:
        if os.path.isfile(user): return user
        raise RuntimeError("CalculiX not found at:\n  %s\nFix the path on the Solver tab." % user)
    for pat in CCX_CANDIDATES:
        for q in sorted(glob.glob(pat)):
            if os.path.isfile(q): return q
    return shutil.which("ccx") or shutil.which("ccx.exe") or shutil.which("ccx_static")

def work_dir(hda):
    hou = __import__("hou")
    base = (hda.evalParm("work_dir") or "").strip() or os.path.join(hou.getenv("HOUDINI_TEMP_DIR") or tempfile.gettempdir(), "structural_analyzer")
    return os.path.join(base, hda.path().strip("/").replace("/", "_"))

def run_analysis(inner, hda):
    hou = __import__("hou")
    t = int(hda.evalParm("analysis_type"))
    ccx = find_ccx(hda.evalParm("ccx_path"))
    if ccx is None and t != 1:
        raise RuntimeError(NO_CCX)
    global _OP, LAST_WARN
    LAST_WARN = []
    with hou.InterruptableOperation("Hardhat analysis", long_operation_name="Hardhat structural analysis",
                                    open_interrupt_dialog=True) as op:
        _OP = op
        try:
            report, short, ok = run(hda, inner.geometry(), workdir=work_dir(hda), ccx=ccx or "ccx")
        finally:
            _OP = None
    print(report)
    try:
        note = ""
        if LAST_WARN:                   # Houdini does not pass inner warnings up to the asset: show them here
            w0 = LAST_WARN[0] if len(LAST_WARN[0]) <= 90 else LAST_WARN[0][:87] + "..."
            note = "\nWARNING: " + w0 + ("  (+%d more, see report)" % (len(LAST_WARN) - 1) if len(LAST_WARN) > 1 else "")
        hda.setComment(short + note); hda.setGenericFlag(hou.nodeFlag.DisplayComment, True)
        hou.ui.setStatusMessage(short + (" | WARNING: see report" if LAST_WARN else ""),
                                severity=hou.severityType.ImportantMessage if ok and not LAST_WARN else hou.severityType.Warning)
    except Exception:
        pass
    if LAST_WARN:                       # geometry and report are already written; this adds the yellow badge
        raise hou.NodeWarning("\n".join(LAST_WARN))
    return report, short, ok

def _report(hda):
    g = hda.node("ANALYZER").geometry()
    a = g.findGlobalAttrib("fea_report")
    return g.attribValue("fea_report") if a else "", (g.attribValue("fea_result") if g.findGlobalAttrib("fea_result") else "")

def show_report(hda):
    hou = __import__("hou")
    hda.node("ANALYZER").cook(force=False)
    rep, short = _report(hda)
    err = hda.node("ANALYZER").errors()
    if err: hou.ui.displayMessage("The analysis did not run:", details="\n".join(err), details_expanded=True, severity=hou.severityType.Error); return
    hou.ui.displayMessage(short or "Report", details=rep, details_expanded=True, title="Hardhat - " + hda.name())

def save_report(hda):
    hou = __import__("hou")
    rep, _ = _report(hda)
    if not rep: hou.ui.displayMessage("No report yet - cook the node first."); return
    p = hou.ui.selectFile(title="Save report", pattern="*.txt", default_value="$HIP/%s_report.txt" % hda.name(), file_type=hou.fileType.Any, chooser_mode=hou.fileChooserMode.Write)
    if p:
        p = hou.expandString(p); open(p, "w").write(rep); hou.ui.displayMessage("Saved:\n" + p)

def check_ccx(hda):
    hou = __import__("hou")
    try: p = find_ccx(hda.evalParm("ccx_path"))
    except RuntimeError as e: hou.ui.displayMessage(str(e), severity=hou.severityType.Error); return
    if p: hou.ui.displayMessage("CalculiX found:\n" + p + "\n\nAll four structure types are available.")
    else: hou.ui.displayMessage(NO_CCX, severity=hou.severityType.Warning)

def group_menu(node, kind="point"):
    r = []
    ins = node.inputs()
    if ins and ins[0] is not None:
        g = ins[0].geometry()
        if g is not None:
            for grp in g.pointGroups(): r += [grp.name(), grp.name()]
    return r
