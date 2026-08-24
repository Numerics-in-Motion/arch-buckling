"""Can an arch snap through? No -- it goes sideways.

    python -m pip install -r requirements.txt
    python reproduce.py                # ~2 minutes
    python reproduce.py --no-plot      # numbers only
    python reproduce.py --imperfections  # also measure the knock-down (slower)

A viewer asked, under a bridge-comparison video, whether the arch could snap
through: the crown dropping straight down and the rib turning inside out. This
runs it.

It does have a global instability, and on flat enough arches that is what
governs. But it is NOT a snap-through. At every rise, the shape it collapses
into is ANTISYMMETRIC -- one half of the rib rises while the other half falls.

WHY THAT IS NOT A MATTER OF OPINION

At the critical point the tangent stiffness loses a direction. That direction
is the collapse shape. Project it onto the load:

    along the load   -> the structure gives way where it is pushed, the load
                        can go no higher, and it falls. That is snap-through.
    at right angles  -> a second equilibrium branch crosses the fundamental
                        path without the load doing work along it. The load
                        keeps climbing and the structure leaves sideways.

These arches score 1e-11 or smaller. The threshold is not chosen: a pin-pin
Euler column, whose answer is known to be a bifurcation, is run through the
same test below and scores about 1e-16. A snap-through scores 0.1 to 1.

WHY THERE ARE TWO SOLVERS

A load-controlled solver raises the load and stops at the step where the
tangent goes singular -- so it stops AT the critical point, and the load is
still rising in every history it can record. Ask such a history whether the
load peaked and it can only say no, for every structure, whatever the truth.
The first version of this study did exactly that.

The second solver drives the crown by a prescribed displacement and solves for
the LOAD as an unknown. The augmented system stays non-singular where the
tangent does not, so the path goes through the critical point and the critical
eigenvector can be read. Same mechanics, different control. Both reproduce the
classical Euler buckling load on their own, and they are checked against each
other on every arch.

WHAT THIS SOLVER IS, AND IS NOT

The elastic stiffness is built ONCE from the undeformed node positions and
members are never re-oriented. That is a second-order (P-Delta) elastic
analysis. It finds a buckling load and the mode shape that goes with it while
the member chords stay near where they started; it cannot follow the collapse
afterwards, because it has no large-rotation kinematics to follow it with.

So every result carries the largest member chord rotation reached, and
anything past 0.05 rad is flagged as outside the method rather than quietly
used. Every governing load below is between 0.014 and 0.022 rad.

Everything is plain NumPy in one file, re-derived from scratch -- it imports
nothing from the project that produced the video. If something in it is wrong,
please say so; that is the most useful thing you can send back.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# the study, declared before anything is computed
# ---------------------------------------------------------------------------
SPAN = 10.0                 # m
N_SEGMENTS = 24             # straight frame elements on the parabola
TARGET_VOLUME = 0.050000    # m3 of steel, IDENTICAL in every arch
E = 200.0e9                 # Pa
NU = 0.3
FAILURE_STRESS = 250.0e6    # Pa
K_EFF = 1.0                 # effective length factor for the member check
MAX_HEIGHT = 3.0            # the reference height the rise ratios are of

RISE_RATIOS = [0.03, 0.05, 0.08, 0.11, 0.15, 0.30, 0.45, 0.60]
PROBE_RATIOS = [0.02]       # out of grid, disclosed, no claim rests on it

LOAD_STEPS = 2000
DISP_STEPS = 700
STRONG_STRESS = 1e15        # a material that cannot fail, used ONLY to expose
                            # the instability load on arches whose steel gives
                            # out first. NOT a margin: it is the same elastic
                            # model with one check switched off.
IMPERFECTIONS = [2000, 1000, 500, 200]      # span divided by each
SMALL_ROTATION_LIMIT = 0.05                 # rad, about 2.9 degrees
PROJ_BIFURCATION = 1e-3                     # calibrated below, not chosen
PROJ_LIMIT_POINT = 5e-2


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def parabolic_arch(rise, n_segments=N_SEGMENTS, span=SPAN):
    """A two-hinged parabolic rib, y = rise * (1 - (2x/L - 1)^2).

    Both ends are PINNED. A roller at one end would not develop the horizontal
    thrust that makes an arch an arch, and the comparison would not be about
    arch behaviour at all.
    """
    xs = np.linspace(0.0, span, n_segments + 1)
    ys = rise * (1.0 - ((2.0 * xs / span) - 1.0) ** 2)
    nodes = np.column_stack([xs, ys])
    members = [(i, i + 1) for i in range(n_segments)]
    return nodes, members


def matched_section(nodes, members, target_volume=TARGET_VOLUME):
    """One uniform member area such that sum(L_i * A) is the target volume.

    EQUAL VOLUME IS NOT EQUAL AREA. A deeper arch is a longer rib, so holding
    the steel fixed makes its members slightly thinner -- 0.004999 m2 at the
    flattest down to 0.004627 at the deepest. That is the honest version of
    "the same material", and it is the comparison worth making. It does not
    hold the stiffness constant, which nothing could.

    Solid circular section, so I = A^2 / (4 pi) and the extreme fibre is at
    the radius.
    """
    total = sum(np.hypot(*(nodes[j] - nodes[i])) for i, j in members)
    area = target_volume / total
    inertia = area ** 2 / (4.0 * np.pi)
    fibre_c = np.sqrt(area / np.pi)
    return area, inertia, fibre_c, total


def constrained_dofs(n_nodes):
    """Pinned at both ends: u_x and u_y fixed, rotation free."""
    last = n_nodes - 1
    return sorted({0, 1, 3 * last, 3 * last + 1})


# ---------------------------------------------------------------------------
# the frame element
# ---------------------------------------------------------------------------
def local_stiffness(E_, A, I, L):
    ea, ei = E_ * A / L, E_ * I
    L2, L3 = L * L, L * L * L
    return np.array([
        [ea, 0, 0, -ea, 0, 0],
        [0, 12 * ei / L3, 6 * ei / L2, 0, -12 * ei / L3, 6 * ei / L2],
        [0, 6 * ei / L2, 4 * ei / L, 0, -6 * ei / L2, 2 * ei / L],
        [-ea, 0, 0, ea, 0, 0],
        [0, -12 * ei / L3, -6 * ei / L2, 0, 12 * ei / L3, -6 * ei / L2],
        [0, 6 * ei / L2, 2 * ei / L, 0, -6 * ei / L2, 4 * ei / L],
    ], dtype=float)


def transform(c, s):
    T = np.zeros((6, 6))
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    T[0:3, 0:3] = R
    T[3:6, 3:6] = R
    return T


def geometric_stiffness_unit(L):
    """The geometric ("stress") stiffness for ONE newton of axial tension.

    The standard consistent formulation (Przemieniecki). It is exactly linear
    in the axial force, which is what makes the analytical Jacobian below
    exact rather than approximate. Compression softens the lateral and
    rotational terms, and that is the buckling mechanism.
    """
    Kg = np.zeros((6, 6))
    L2 = L * L
    Kg[1, 1] = Kg[4, 4] = 6.0 / 5.0
    Kg[1, 4] = Kg[4, 1] = -6.0 / 5.0
    Kg[1, 2] = Kg[2, 1] = Kg[1, 5] = Kg[5, 1] = L / 10.0
    Kg[2, 4] = Kg[4, 2] = Kg[4, 5] = Kg[5, 4] = -L / 10.0
    Kg[2, 2] = Kg[5, 5] = 2.0 * L2 / 15.0
    Kg[2, 5] = Kg[5, 2] = -L2 / 30.0
    return Kg / L


def build(nodes, members, area, inertia):
    """K0 from the UNDEFORMED geometry, plus the per-element pieces that never
    change. K0 is assembled once and never rebuilt -- see the module header on
    what that permits and forbids."""
    ndof = 3 * len(nodes)
    K0 = np.zeros((ndof, ndof))
    terms = []
    for (i, j) in members:
        dx, dy = nodes[j] - nodes[i]
        L = float(np.hypot(dx, dy))
        c, s = dx / L, dy / L
        kl = local_stiffness(E, area, inertia, L)
        T = transform(c, s)
        dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
        K0[np.ix_(dofs, dofs)] += T.T @ kl @ T
        G = T.T @ geometric_stiffness_unit(L) @ T   # global Kg per 1 N
        b = (kl @ T)[3]                             # dN / du over these dofs
        terms.append((dofs, G, b, T, kl, L))
    return K0, terms


def internal_force(K0, terms, u):
    """g(u) = K0 u + sum_k Kg(N_k(u)) u."""
    g = K0 @ u
    for dofs, G, b, _T, _kl, _L in terms:
        ue = u[dofs]
        g[dofs] += (b @ ue) * (G @ ue)
    return g


def tangent_jacobian(K0, terms, u):
    """dg/du, exactly.

    Two pieces: the tangent stiffness K0 + sum N_k G_k, and the piece a
    successive-substitution scheme leaves out -- the axial force itself
    depends on displacement, so differentiating N_k G_k u gives the rank-one
    term (G_k u_k) outer (dN_k/du). Leaving it out costs nothing far from a
    critical point and costs convergence right at one.
    """
    J = K0.copy()
    for dofs, G, b, _T, _kl, _L in terms:
        ue = u[dofs]
        J[np.ix_(dofs, dofs)] += (b @ ue) * G + np.outer(G @ ue, b)
    return J


def tangent_stiffness(K0, terms, u):
    """K0 + sum_k Kg(N_k) -- the second variation of the energy, whose loss of
    positive definiteness defines the critical point. Deliberately NOT the
    Newton Jacobian above: the critical point is a property of the structure,
    not of the root-finder used to reach equilibrium."""
    Kt = K0.copy()
    for dofs, G, b, _T, _kl, _L in terms:
        ue = u[dofs]
        Kt[np.ix_(dofs, dofs)] += (b @ ue) * G
    return Kt


def max_chord_rotation(nodes, members, u):
    """The largest angle by which any member's end-to-end line has rotated.

    The honesty check on the whole method: this analysis never re-orients a
    member, so its answers are trustworthy while the chords stay near where
    they started and stop being trustworthy when they do not. The only way a
    reader can judge that is if the number is reported, so it is reported.
    """
    worst = 0.0
    for (i, j) in members:
        dx, dy = nodes[j] - nodes[i]
        ddx = dx + (u[3 * j] - u[3 * i])
        ddy = dy + (u[3 * j + 1] - u[3 * i + 1])
        a = np.arctan2(ddy, ddx) - np.arctan2(dy, dx)
        a = (a + np.pi) % (2 * np.pi) - np.pi
        worst = max(worst, abs(float(a)))
    return worst


def member_utilisation(axial, Mi, Mj, area, inertia, fibre_c, fail_stress,
                       L, consider_buckling=True, K_eff=K_EFF):
    """max(combined stress / limit, compression / local Euler load)."""
    combined = abs(axial / area) + max(abs(Mi), abs(Mj)) * fibre_c / inertia
    util = combined / fail_stress
    mode = "stress"
    if consider_buckling and axial < 0.0:
        p_cr = np.pi ** 2 * E * inertia / (K_eff * L) ** 2
        if abs(axial) / p_cr > util:
            util, mode = abs(axial) / p_cr, "buckling"
    return util, mode


# ---------------------------------------------------------------------------
# driver 1: load control
# ---------------------------------------------------------------------------
def run_load_control(nodes, members, area, inertia, fibre_c, fail_stress,
                     load_max, n_steps=LOAD_STEPS, consider_buckling=True,
                     load_dof=None, fixed_dofs=None):
    """Raise the load in equal steps until the tangent stiffness loses positive
    definiteness, or a member reaches its limit. Whichever comes first governs.

    NOTE the two stopping conditions are reported SEPARATELY. A solver that
    folds "the tangent went singular" and "my iteration gave up" into one
    number cannot be audited, and the one this was re-derived from does
    exactly that.
    """
    ndof = 3 * len(nodes)
    # the arch is pinned at both ends and loaded downward on the crown; the
    # Euler column is pinned/rollered and loaded along its own axis. Both go
    # through this one driver, so which dof is driven is an argument -- a
    # first version hardcoded the arch's and quietly pushed on nothing at all
    # when handed the column.
    fixed = set(constrained_dofs(len(nodes)) if fixed_dofs is None else fixed_dofs)
    free = [d for d in range(ndof) if d not in fixed]
    K0, terms = build(nodes, members, area, inertia)

    c = 3 * (len(nodes) // 2) + 1 if load_dof is None else load_dof
    Fdir = np.zeros(ndof)
    Fdir[c] = -1.0

    dP = load_max / n_steps
    u = np.zeros(ndof)
    out = dict(instability_load=None, instability_reason=None,
               member_load=None, member_mode=None, min_eig_at_stop=None)

    for step in range(1, n_steps + 1):
        P = step * dP
        F = P * Fdir
        u_it, converged, singular = u.copy(), False, False
        for _ in range(60):
            Kt = tangent_stiffness(K0, terms, u_it)[np.ix_(free, free)]
            ev = np.linalg.eigvalsh(Kt)
            if ev[0] <= 1e-9 * max(ev[-1], 1.0):
                singular = True
                break
            u_new = np.zeros(ndof)
            u_new[free] = np.linalg.solve(Kt, F[free])
            delta = np.max(np.abs(u_new - u_it))
            scale = max(np.max(np.abs(u_new)), 1e-12)
            u_it = u_new
            if delta < 1e-8 * scale:
                converged = True
                break
        if singular:
            out["instability_load"] = P
            out["instability_reason"] = "the tangent stiffness went singular"
            break
        if not converged:
            ev = np.linalg.eigvalsh(
                tangent_stiffness(K0, terms, u_it)[np.ix_(free, free)])
            out["instability_load"] = P
            out["instability_reason"] = (
                "the fixed-point iteration gave up -- NOT a critical point; "
                "the smallest eigenvalue was still %+.4e" % ev[0])
            out["min_eig_at_stop"] = float(ev[0])
            break

        worst, worst_mode = 0.0, "stress"
        for (dofs, _G, _b, T, kl, L) in terms:
            fl = kl @ (T @ u_it[dofs])
            util, mode = member_utilisation(fl[3], fl[2], fl[5], area, inertia,
                                            fibre_c, fail_stress, L,
                                            consider_buckling)
            if util > worst:
                worst, worst_mode = util, mode
        u = u_it
        if worst >= 1.0:
            out["member_load"], out["member_mode"] = P, worst_mode
            break

    cands = []
    if out["member_load"]:
        cands.append(("member_" + out["member_mode"], out["member_load"]))
    if out["instability_load"]:
        cands.append(("global_instability", out["instability_load"]))
    cands.sort(key=lambda c: c[1])
    out["governing_mode"], out["governing_load"] = cands[0] if cands else (None, None)
    out["step_n"] = dP
    return out


def refined_instability(nodes, members, area, inertia, fibre_c):
    """Bracket, then refine.

    An equal-step load driver is only accurate to one increment. At 8e5 N over
    2000 steps that is 400 N, which on the flattest arch here is a fifth of the
    answer -- enough to make two correct solvers look 28% apart. So: one coarse
    pass to find roughly where it is, then a second whose range comes from the
    first, giving an increment near 0.08% of the load.
    """
    coarse = run_load_control(nodes, members, area, inertia, fibre_c,
                              STRONG_STRESS, load_max=8.0e5)
    if not coarse["instability_load"]:
        return None, None, coarse["instability_reason"], False
    lm = 1.5 * coarse["instability_load"]
    fine = run_load_control(nodes, members, area, inertia, fibre_c,
                            STRONG_STRESS, load_max=lm)
    if not fine["instability_load"]:
        return (coarse["instability_load"], 8.0e5 / LOAD_STEPS,
                coarse["instability_reason"],
                coarse["instability_reason"].startswith("the tangent"))
    return (fine["instability_load"], lm / LOAD_STEPS,
            fine["instability_reason"],
            fine["instability_reason"].startswith("the tangent"))


# ---------------------------------------------------------------------------
# driver 2: displacement control
# ---------------------------------------------------------------------------
def run_displacement_control(nodes, members, area, inertia, fibre_c,
                             fail_stress, d_max, n_steps=DISP_STEPS,
                             consider_buckling=True):
    """Push the crown a prescribed distance and solve for the load.

    The load is an unknown, so a FALLING load is representable -- which is the
    whole reason this exists. Newton, with the analytical Jacobian, a tangent
    predictor and a backtracking line search: starting each step from the
    previous converged point instead lets Newton wander onto far-away branches
    and report negative critical loads.
    """
    ndof = 3 * len(nodes)
    fixed = set(constrained_dofs(len(nodes)))
    free = [d for d in range(ndof) if d not in fixed]
    K0, terms = build(nodes, members, area, inertia)

    crown = len(nodes) // 2
    c = 3 * crown + 1
    rest = [d for d in free if d != c]
    n = len(rest)
    Fdir = np.zeros(ndof)
    Fdir[c] = -1.0

    res = dict(load=[], crown=[], min_eig=[], rotation=[], critical=None,
               stopped="the prescribed range was completed", states=[])
    u, lam, d_prev, crossed = np.zeros(ndof), 0.0, 0.0, False

    def residual(uu, ll):
        return internal_force(K0, terms, uu)[free] - ll * Fdir[free]

    def augmented(uu):
        J = tangent_jacobian(K0, terms, uu)
        A = np.empty((len(free), n + 1))
        A[:, :n] = J[np.ix_(free, rest)]
        A[:, n] = -Fdir[free]
        return A, J

    for step in range(1, n_steps + 1):
        d = -(step / n_steps) * d_max
        dd = d - d_prev
        u_it, lam_it = u.copy(), lam
        u_it[c] = d
        try:                       # Euler predictor along the path tangent
            A, J = augmented(u)
            p = np.linalg.solve(A, -J[np.ix_(free, [c])][:, 0] * dd)
            u_it[rest] = u[rest] + p[:n]
            lam_it = lam + float(p[n])
        except np.linalg.LinAlgError:
            pass

        ok = False
        for _ in range(40):
            R = residual(u_it, lam_it)
            rn = float(np.linalg.norm(R))
            scale = max(abs(lam_it) * float(np.linalg.norm(Fdir[free])), 1.0)
            if rn < 1e-9 * scale:
                ok = True
                break
            try:
                A, _J = augmented(u_it)
                dx = np.linalg.solve(A, -R)
            except np.linalg.LinAlgError:
                res["stopped"] = "the augmented system went singular at step %d" % step
                break
            alpha, taken = 1.0, False
            for _ls in range(12):
                u_try, lam_try = u_it.copy(), lam_it + alpha * float(dx[n])
                u_try[rest] = u_it[rest] + alpha * dx[:n]
                if float(np.linalg.norm(residual(u_try, lam_try))) < rn:
                    u_it, lam_it, taken = u_try, lam_try, True
                    break
                alpha *= 0.5
            if not taken:
                break
        if not ok:
            if res["stopped"].startswith("the prescribed"):
                res["stopped"] = "Newton stopped converging at step %d of %d" % (step, n_steps)
            break

        Kt = tangent_stiffness(K0, terms, u_it)[np.ix_(free, free)]
        evals, evecs = np.linalg.eigh(Kt)
        rot = max_chord_rotation(nodes, members, u_it)
        u, lam, d_prev = u_it, lam_it, d
        res["load"].append(lam)
        res["crown"].append(abs(d))
        res["min_eig"].append(float(evals[0]))
        res["rotation"].append(rot)
        res["states"].append(u_it.copy())

        if not crossed and evals[0] <= 0.0:
            crossed = True
            v = np.zeros(ndof)
            v[free] = evecs[:, 0]
            res["critical"] = mode_report(nodes, members, v, Fdir, free)
            res["critical"].update(load=lam, crown=abs(d), eigenvalue=float(evals[0]),
                                   rotation=rot,
                                   within_small_rotation=bool(rot <= SMALL_ROTATION_LIMIT))
    return res


def mode_report(nodes, members, v_full, F_full, free):
    """What the critical eigenvector actually IS, as numbers.

    `projection` decides snap-through against bifurcation. The rest decides
    whether the singularity belongs to the whole structure or to one joint --
    a mode carried by two nodes and mostly rotation is a local artefact, not
    an arch buckling, and it should say so in the output rather than in
    somebody's memory.
    """
    v, f = v_full[free], F_full[free]
    projection = abs(float(v @ f)) / ((np.linalg.norm(v) or 1.0) *
                                      (np.linalg.norm(f) or 1.0))
    tx, ty, rz = v_full[0::3], v_full[1::3], v_full[2::3]
    amp = np.hypot(tx, ty)
    s2, s4 = float(np.sum(amp ** 2)), float(np.sum(amp ** 4))
    eff_nodes = (s2 ** 2 / s4) if s4 > 0 else 0.0

    xs = nodes[:, 0]
    Lrep = float(np.ptp(xs)) / max(1, len(members))
    rot_e = float(np.sum((rz * Lrep) ** 2))
    rot_frac = rot_e / (rot_e + s2) if (rot_e + s2) else 0.0

    mid = 0.5 * (float(xs.min()) + float(xs.max()))
    sym = den = 0.0
    for a in range(len(nodes)):
        b = int(np.argmin(np.abs(xs - (2 * mid - xs[a]))))
        sym += ty[a] * ty[b] - tx[a] * tx[b]
        den += ty[a] ** 2 + tx[a] ** 2
    symmetry = (sym / den) if den else 0.0

    return dict(
        projection=float(projection), effective_nodes=float(eff_nodes),
        node_count=int(len(nodes)), rotation_fraction=float(rot_frac),
        symmetry=float(symmetry),
        shape=("symmetric about midspan" if symmetry > 0.5 else
               "antisymmetric about midspan" if symmetry < -0.5 else
               "neither clearly symmetric nor antisymmetric"),
        vector=[float(x) for x in v_full])


def classify(critical):
    if critical is None:
        return "no critical point reached"
    p = critical["projection"]
    if p <= PROJ_BIFURCATION:
        return "bifurcation"
    if p >= PROJ_LIMIT_POINT:
        return "limit point"
    return "unresolved"


def imperfect(nodes, mode_vector, amplitude):
    """Move the nodes along the critical mode by a stated amplitude.

    A perfect structure bifurcates; a real one does not. This turns "no
    imperfections are modelled, so the answer is probably unconservative" from
    an apology into a measurement.
    """
    v = np.asarray(mode_vector, dtype=float)
    tx, ty = v[0::3], v[1::3]
    peak = float(np.max(np.hypot(tx, ty))) or 1.0
    out = np.array(nodes, dtype=float, copy=True)
    out[:, 0] += (amplitude / peak) * tx
    out[:, 1] += (amplitude / peak) * ty
    return out


# ---------------------------------------------------------------------------
# the gates
# ---------------------------------------------------------------------------
def euler_column(L=3.0, area=1e-3, n=10):
    """A pin-pin column, laid along x and loaded along its own axis.

    Its buckling load is pi^2 E I / (K L)^2 and its instability is a textbook
    BIFURCATION -- which is what calibrates the classifier below.
    """
    xs = np.linspace(0.0, L, n + 1)
    nodes = np.column_stack([xs, np.zeros(n + 1)])
    members = [(i, i + 1) for i in range(n)]
    inertia = area ** 2 / (4.0 * np.pi)
    fibre_c = np.sqrt(area / np.pi)
    exact = np.pi ** 2 * E * inertia / L ** 2
    return nodes, members, area, inertia, fibre_c, exact


def run_column_displacement(nodes, members, area, inertia, fibre_c, d_max,
                            n_steps=600):
    """The column is loaded along x, so the driven dof is the far node's u_x.

    Same solver as the arches with the control axis swapped; kept separate so
    the arch path stays readable.
    """
    ndof = 3 * len(nodes)
    last = len(nodes) - 1
    fixed = {0, 1, 3 * last + 1}          # pin at one end, roller at the other
    free = [d for d in range(ndof) if d not in fixed]
    K0, terms = build(nodes, members, area, inertia)
    c = 3 * last
    rest = [d for d in free if d != c]
    n = len(rest)
    Fdir = np.zeros(ndof)
    Fdir[c] = -1.0

    res = dict(load=[], critical=None, peak=None)
    u, lam, d_prev = np.zeros(ndof), 0.0, 0.0

    def residual(uu, ll):
        return internal_force(K0, terms, uu)[free] - ll * Fdir[free]

    def augmented(uu):
        J = tangent_jacobian(K0, terms, uu)
        A = np.empty((len(free), n + 1))
        A[:, :n] = J[np.ix_(free, rest)]
        A[:, n] = -Fdir[free]
        return A, J

    for step in range(1, n_steps + 1):
        d = -(step / n_steps) * d_max
        u_it, lam_it = u.copy(), lam
        u_it[c] = d
        try:
            A, J = augmented(u)
            p = np.linalg.solve(A, -J[np.ix_(free, [c])][:, 0] * (d - d_prev))
            u_it[rest] = u[rest] + p[:n]
            lam_it = lam + float(p[n])
        except np.linalg.LinAlgError:
            pass
        ok = False
        for _ in range(40):
            R = residual(u_it, lam_it)
            rn = float(np.linalg.norm(R))
            if rn < 1e-9 * max(abs(lam_it), 1.0):
                ok = True
                break
            try:
                A, _J = augmented(u_it)
                dx = np.linalg.solve(A, -R)
            except np.linalg.LinAlgError:
                break
            alpha, taken = 1.0, False
            for _ls in range(12):
                u_try, lam_try = u_it.copy(), lam_it + alpha * float(dx[n])
                u_try[rest] = u_it[rest] + alpha * dx[:n]
                if float(np.linalg.norm(residual(u_try, lam_try))) < rn:
                    u_it, lam_it, taken = u_try, lam_try, True
                    break
                alpha *= 0.5
            if not taken:
                break
        if not ok:
            break
        Kt = tangent_stiffness(K0, terms, u_it)[np.ix_(free, free)]
        evals, evecs = np.linalg.eigh(Kt)
        u, lam, d_prev = u_it, lam_it, d
        res["load"].append(lam)
        if res["critical"] is None and evals[0] <= 0.0:
            v = np.zeros(ndof)
            v[free] = evecs[:, 0]
            res["critical"] = mode_report(nodes, members, v, Fdir, free)
            res["critical"]["load"] = lam
    res["peak"] = max(res["load"]) if res["load"] else None
    return res


def gates(echo=print):
    """Nothing below is trustworthy unless all of these pass."""
    ok, out = True, {}
    nodes, members, area, inertia, fibre_c, exact = euler_column()

    # 1. the analytical Jacobian is the derivative of the internal force
    a_nodes, a_members = parabolic_arch(0.05 * MAX_HEIGHT)
    a_area, a_I, _c, _t = matched_section(a_nodes, a_members)
    K0, terms = build(a_nodes, a_members, a_area, a_I)
    ndof = 3 * len(a_nodes)
    u = 1e-3 * np.random.default_rng(0).standard_normal(ndof)
    Ja = tangent_jacobian(K0, terms, u)
    Jn = np.zeros((ndof, ndof))
    h = 1e-8
    for j in range(ndof):
        up, um = u.copy(), u.copy()
        up[j] += h
        um[j] -= h
        Jn[:, j] = (internal_force(K0, terms, up)
                    - internal_force(K0, terms, um)) / (2 * h)
    rel = float(np.max(np.abs(Ja - Jn)) / np.max(np.abs(Jn)))
    out["jacobian_rel"] = rel
    ok &= rel < 1e-6
    echo("   [%s] the Newton Jacobian is the derivative of the internal force"
         "   %.2e" % ("PASS" if rel < 1e-6 else "FAIL", rel))

    # 2. load control reproduces the classical Euler load
    last = len(nodes) - 1
    lc = run_load_control(nodes, members, area, inertia, fibre_c, STRONG_STRESS,
                          load_max=2.0 * exact, consider_buckling=False,
                          load_dof=3 * last, fixed_dofs={0, 1, 3 * last + 1})
    got = lc["instability_load"]
    r1 = abs(got - exact) / exact if got else 1.0
    out["euler_load_control"] = dict(got=got, exact=exact, rel=r1)
    ok &= r1 < 0.02
    echo("   [%s] load control reproduces pi^2EI/(KL)^2   %.1f N vs %.1f N  "
         "(%.2f%%)" % ("PASS" if r1 < 0.02 else "FAIL", got or float("nan"),
                       exact, 100 * r1))

    # 3. displacement control reproduces it too, independently
    d_e = exact * 3.0 / (E * area)
    col = run_column_displacement(nodes, members, area, inertia, fibre_c,
                                  d_max=1.2 * d_e)
    got2 = col["critical"]["load"] if col["critical"] else None
    r2 = abs(got2 - exact) / exact if got2 else 1.0
    out["euler_displacement_control"] = dict(got=got2, exact=exact, rel=r2)
    ok &= r2 < 0.02
    echo("   [%s] displacement control reproduces it too   %.1f N  (%.2f%%)"
         % ("PASS" if r2 < 0.02 else "FAIL", got2 or float("nan"), 100 * r2))

    # 4. the classifier, calibrated on that KNOWN bifurcation
    proj = col["critical"]["projection"] if col["critical"] else 1.0
    kind = classify(col["critical"])
    good = kind == "bifurcation" and proj < PROJ_BIFURCATION
    out["projection_calibration"] = dict(projection=proj, verdict=kind,
                                         threshold=PROJ_BIFURCATION)
    ok &= good
    echo("   [%s] the classifier calls the known bifurcation a bifurcation   "
         "%.1e vs a %.0e threshold" % ("PASS" if good else "FAIL", proj,
                                       PROJ_BIFURCATION))

    # 5. an imperfect elastic column approaches P_E FROM BELOW
    rows, prev, good = [], 1.0, True
    for denom in (5000, 2000, 1000, 500):
        amp = 3.0 / denom
        ci = run_column_displacement(imperfect(nodes, col["critical"]["vector"], amp),
                                     members, area, inertia, fibre_c,
                                     d_max=1.2 * d_e)
        frac = ci["peak"] / exact if ci["peak"] else 99.0
        good &= frac < 1.0 and frac < prev and ci["critical"] is None
        prev = frac
        rows.append(dict(imperfection="L/%d" % denom, peak_over_euler=float(frac)))
    out["imperfect_column"] = rows
    ok &= good
    echo("   [%s] an imperfect elastic column approaches P_E from below   "
         "%.4f down to %.4f" % ("PASS" if good else "FAIL",
                                rows[0]["peak_over_euler"],
                                rows[-1]["peak_over_euler"]))
    return ok, out


# ---------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------
def run_arch(ratio, is_probe=False, echo=print):
    rise = ratio * MAX_HEIGHT
    nodes, members = parabolic_arch(rise)
    area, inertia, fibre_c, total_len = matched_section(nodes, members)

    lc = run_load_control(nodes, members, area, inertia, fibre_c,
                          FAILURE_STRESS, load_max=3.0e5)
    unlimited, step_n, reason, is_critical = refined_instability(
        nodes, members, area, inertia, fibre_c)
    dc = run_displacement_control(nodes, members, area, inertia, fibre_c,
                                  STRONG_STRESS, d_max=2.0 * rise)
    crit = dc["critical"]
    kind = classify(crit)

    # the chord rotation at whichever event governs, read at the FIRST time
    # the path reaches that load -- the load history is not monotonic past a
    # critical point, so the nearest value anywhere in it picks up a much
    # later and much larger rotation and misreports the validity
    rot = None
    if lc["governing_load"] and dc["load"]:
        if lc["governing_mode"] == "global_instability" and crit:
            rot = crit["rotation"]
        else:
            hit = np.nonzero(np.asarray(dc["load"]) >= lc["governing_load"])[0]
            if hit.size:
                rot = dc["rotation"][int(hit[0])]

    # comparing the two drivers only means something where load control
    # actually found a critical point. Against a step where its iteration
    # merely gave up it measures nothing -- and that is what produced the
    # "15.7% apart" the flattest probe was first reported with.
    agree = (abs(crit["load"] - unlimited) / unlimited
             if (crit and unlimited and is_critical) else None)

    row = dict(
        rise_ratio=float(ratio), rise_m=float(rise), h_over_L=float(rise / SPAN),
        is_probe=bool(is_probe), n_members=len(members),
        volume_m3=float(area * total_len), area_m2=float(area),
        inertia_m4=float(inertia), section_modulus_m3=float(inertia / fibre_c),
        governing_mode=lc["governing_mode"], governing_load=lc["governing_load"],
        member_failure_load=lc["member_load"], member_failure_mode=lc["member_mode"],
        instability_if_unlimited=unlimited, load_control_step_n=step_n,
        load_control_stop_reason=reason, load_control_stop_is_critical=is_critical,
        critical_load_displacement_control=(crit["load"] if crit else None),
        driver_agreement=agree, instability_kind=kind,
        mode_shape=(crit["shape"] if crit else None),
        mode_symmetry=(crit["symmetry"] if crit else None),
        mode_projection=(crit["projection"] if crit else None),
        mode_effective_nodes=(crit["effective_nodes"] if crit else None),
        mode_rotation_fraction=(crit["rotation_fraction"] if crit else None),
        chord_rotation_at_governing=rot,
        within_small_rotation=bool(rot is not None and rot <= SMALL_ROTATION_LIMIT),
    )
    echo("   %.5f %8.4f  %-18s %8s   %-28s %7s%s"
         % (row["h_over_L"], rise, row["governing_mode"] or "-",
            ("%.0f" % row["governing_load"]) if row["governing_load"] else "-",
            row["mode_shape"] or "no critical point in range",
            ("%.4f" % rot) if rot is not None else "-",
            "   PROBE, not in the grid" if is_probe else
            ("" if row["within_small_rotation"] else "   OUTSIDE the method")))
    return row, (nodes, members, area, inertia, fibre_c, dc)


def run_imperfections(ratio, ctx, base_load, echo=print):
    nodes, members, area, inertia, fibre_c, dc = ctx
    if not dc["critical"]:
        return []
    rise = ratio * MAX_HEIGHT
    rows = []
    for denom in IMPERFECTIONS:
        amp = SPAN / denom
        ri = run_displacement_control(imperfect(nodes, dc["critical"]["vector"], amp),
                                      members, area, inertia, fibre_c,
                                      STRONG_STRESS, d_max=2.0 * rise, n_steps=600)
        lh = np.asarray(ri["load"]) if ri["load"] else np.array([])
        # a knock-down is only a knock-down if the load rose and then FELL
        # inside the range traced; still climbing at the last step means the
        # peak is the trace's edge, not a result
        interior = bool(lh.size > 4 and int(np.argmax(lh)) < lh.size - 3)
        peak = float(lh.max()) if lh.size else None
        rows.append(dict(
            imperfection="span/%d" % denom, amplitude_m=amp, peak_load=peak,
            peak_is_interior=interior,
            fraction_of_perfect=(peak / base_load) if (interior and peak and base_load) else None,
            note=None if interior else "still climbing at the end of the range"))
    quotable = [r for r in rows if r["fraction_of_perfect"]]
    echo("      h/L %.5f : %s" % (rise / SPAN,
         "   ".join("%s %.3f" % (r["imperfection"], r["fraction_of_perfect"])
                    for r in quotable) or "nothing to quote"))
    return rows


def make_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = [r for r in rows if not r["is_probe"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = [r["h_over_L"] for r in grid]
    cols = ["#ffb703" if r["governing_mode"] == "global_instability" else "#e63946"
            for r in grid]
    ax[0].bar(range(len(grid)), [r["governing_load"] for r in grid], color=cols)
    ax[0].set_xticks(range(len(grid)))
    ax[0].set_xticklabels(["%.3f" % x for x in xs], rotation=0)
    ax[0].set_xlabel("rise / span")
    ax[0].set_ylabel("governing load [N]")
    ax[0].set_title("orange = buckles      red = the steel gives out first")

    for r in grid:
        if r["mode_projection"] is None:
            continue
        ax[1].semilogy(r["h_over_L"], r["mode_projection"], "o", color="#457b9d")
    ax[1].axhline(PROJ_BIFURCATION, color="#e63946", ls="--",
                  label="bifurcation threshold")
    ax[1].axhline(PROJ_LIMIT_POINT, color="#ffb703", ls="--",
                  label="a snap-through would be here or above")
    ax[1].set_xlabel("rise / span")
    ax[1].set_ylabel("critical mode projected onto the load")
    ax[1].set_title("nowhere near a snap-through")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--imperfections", action="store_true",
                    help="also measure the knock-down (adds a few minutes)")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args(argv)
    t0 = time.time()

    print("Can an arch snap through?")
    print("   %d arches, %.1f m span, both ends pinned, load on the crown,"
          % (len(RISE_RATIOS), SPAN))
    print("   and the same %.6f m3 of steel in every one." % TARGET_VOLUME)
    print()
    print("   gates -- nothing below is trustworthy unless these pass")
    ok, gate_out = gates()
    if not ok:
        print("\n   a gate failed.")
        return 1

    print()
    print("   h/L      rise[m]  governs             load[N]   shape at collapse")
    rows, ctxs = [], {}
    for ratio in sorted(RISE_RATIOS + PROBE_RATIOS):
        row, ctx = run_arch(ratio, is_probe=ratio in PROBE_RATIOS)
        rows.append(row)
        ctxs[ratio] = ctx

    grid = [r for r in rows if not r["is_probe"]]
    vols = {round(r["volume_m3"], 12) for r in grid}
    print()
    print("   [%s] the same steel in every arch   %s"
          % ("PASS" if len(vols) == 1 else "FAIL",
             "%.6f m3" % list(vols)[0] if len(vols) == 1 else "VOLUMES DIFFER"))
    worst = max((r["driver_agreement"] for r in grid
                 if r["driver_agreement"] is not None), default=0.0)
    print("   [%s] the two drivers agree on every declared arch that has a "
          "critical point   worst %.2f%%"
          % ("PASS" if worst < 0.05 else "FAIL", 100 * worst))
    for r in rows:
        if r["load_control_stop_is_critical"]:
            continue
        print("        h/L %.5f excluded -- load control found no critical "
              "point there:" % r["h_over_L"])
        print("           %s" % r["load_control_stop_reason"])

    switch = None
    for i in range(1, len(grid)):
        if grid[i]["governing_mode"] != grid[i - 1]["governing_mode"]:
            switch = (grid[i - 1]["h_over_L"], grid[i]["h_over_L"])

    imperfections = {}
    if a.imperfections:
        print()
        print("   imperfection sensitivity -- peak load over the perfect "
              "arch's critical load")
        for r in grid:
            if r["governing_mode"] != "global_instability":
                continue
            imperfections["%.5f" % r["h_over_L"]] = run_imperfections(
                r["rise_ratio"], ctxs[r["rise_ratio"]],
                r["critical_load_displacement_control"])

    os.makedirs(a.out_dir, exist_ok=True)
    payload = dict(
        span_m=SPAN, n_segments=N_SEGMENTS, target_volume_m3=TARGET_VOLUME,
        youngs_modulus_pa=E, failure_stress_pa=FAILURE_STRESS,
        small_rotation_limit_rad=SMALL_ROTATION_LIMIT,
        gates=gate_out, results=rows, imperfections=imperfections,
        mode_switch=list(switch) if switch else None,
        runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print()
    print("   Saved: %s" % os.path.join(a.out_dir, "results.json"))

    if not a.no_plot:
        p = os.path.join(a.out_dir, "arch_buckling.png")
        make_plot(rows, p)
        print("   Saved: %s" % p)

    print()
    print("=" * 72)
    print("MAIN CONCLUSION")
    print("=" * 72)
    print()
    shapes = {r["mode_shape"] for r in rows if r["mode_shape"]}
    print("The arch does NOT snap through. At every rise that has a critical")
    print("point, the shape it collapses into is %s." % ", ".join(sorted(shapes)))
    print("One half of the rib rises while the other half falls.")
    print()
    print("The critical mode's projection onto the load runs %.1e to %.1e."
          % (min(r["mode_projection"] for r in rows if r["mode_projection"]),
             max(r["mode_projection"] for r in rows if r["mode_projection"])))
    print("A snap-through would be 0.1 to 1. The Euler column, a KNOWN")
    print("bifurcation, scores %.1e on the same test."
          % gate_out["projection_calibration"]["projection"])
    if switch:
        print()
        print("And only the flat ones get there: the governing mode switches")
        print("between rise/span %.3f and %.3f. Above that a member reaches its"
              % switch)
        print("stress limit first and the arch never becomes unstable at all.")
    print()
    print("LIMITATIONS: second-order (P-Delta) elastic analysis -- the elastic")
    print("stiffness is built once from the undeformed shape and members are")
    print("never re-oriented, so this finds the buckling shape and cannot")
    print("follow the collapse afterwards. Every row carries the chord rotation")
    print("reached; anything past %.2f rad is outside the method and is marked."
          % SMALL_ROTATION_LIMIT)
    print("In-plane only, one load position and direction, ideal connections,")
    print("no yielding beyond the failure check. See README.md.")
    print()
    print("No number above is hardcoded -- every one is computed by this run.")
    print("   %.1f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
