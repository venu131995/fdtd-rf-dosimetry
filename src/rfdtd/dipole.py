"""Reference dipole above a flat phantom (the IEEE 1528 system-validation set-up) at 900 MHz.

Thin-wire dipole along y (a line of zero Ey edges, length ~149 mm) with a one-cell gap feed in which Ey is set to the
source voltage over the gap. The dipole axis is 15 mm above the liquid surface, with a 2 mm low-loss shell between.
Liquid: head target eps_r 41.5, sigma 0.97 S/m (3GPP TS 34.114), density 1000 kg/m3, 0.4 wavelengths across the
dipole (x) by 0.6 wavelengths along it (y), 150 mm deep. The feed current is the loop integral of H around the feed edge; SAR is scaled to 1 W accepted power and
averaged over 1 g and 10 g cubes that lie entirely in the liquid.

With power_balance=True the H phasors are also recorded and the accepted power is compared with the power absorbed in
the liquid plus the power leaving a closed box just inside the PML (time-averaged Poynting flux).
"""
import numpy as np

from .sources import Phasor
from .sphere import centre_fields
from .yee import C0, Grid


def run(dx, f=900e6, length=0.149, spacing=0.015, shell=0.002, eps_shell=3.7, eps_liq=41.5, sig_liq=0.97,
        depth=0.150, margin=0.04, npml=10, periods=20, avg_periods=3, power_balance=False, verbose=False):
    lam = C0 / f
    Lx, Ly = 0.4 * lam, 0.6 * lam
    nx = int(np.ceil((Lx + 2 * margin) / dx)) + 2 * npml
    ny = int(np.ceil((Ly + 2 * margin) / dx)) + 2 * npml
    nz = int(np.ceil((depth + shell + spacing + 2 * margin) / dx)) + 2 * npml
    g = Grid((nx, ny, nz), dx, npml)
    ic, jc = nx // 2, ny // 2
    k_liq_top = npml + int(round(margin / dx)) + int(round(depth / dx))       # first cell index above the liquid
    k_shell = int(round(shell / dx))
    k_dip = k_liq_top + int(round(spacing / dx))                              # E-node plane of the dipole axis
    hx, hy = int(round(Lx / dx / 2)), int(round(Ly / dx / 2))
    liq = (slice(ic - hx, ic + hx), slice(jc - hy, jc + hy), slice(k_liq_top - int(round(depth / dx)), k_liq_top))
    g.eps[liq] = eps_liq
    g.sig[liq] = sig_liq
    g.eps[ic - hx:ic + hx, jc - hy:jc + hy, k_liq_top:k_liq_top + k_shell] = eps_shell
    g.edge_coeffs()
    half = int(round(length / dx / 2))
    wire = (ic, slice(jc - half, jc + half + 1), k_dip)        # Ey edges from jc-half .. jc+half (feed at jc)
    w = 2 * np.pi * f
    ramp = 3.0 / f
    ph = Phasor(w, ["Ex", "Ey", "Ez"])
    phH = Phasor(w, ["Hx", "Hy", "Hz"]) if power_balance else None
    vph, iph = 0.0 + 0j, 0.0 + 0j
    T = 1.0 / f
    n_steps = int(periods * T / g.dt)
    start = n_steps - int(avg_periods * T / g.dt)
    t = 0.0
    for s in range(n_steps):
        g.update_h()
        g.update_e()
        t += g.dt
        r = min(1.0, t / ramp)
        v = r * r * (3 - 2 * r) * np.sin(w * t)                # 1 V amplitude
        g.Ey[wire] = 0.0
        g.Ey[ic, jc, k_dip] = -v / dx
        if s >= start:
            ph.add(g, t)
            if phH is not None:
                phH.add(g, t - 0.5 * g.dt)              # H was last updated half a step before E
            # feed current: loop of H around the Ey edge at (ic, jc+1/2, k_dip); H at t - dt/2, phase-corrected below
            # Ampere: I_y = loop integral = dx (dHx/dz - dHz/dx) around the edge; positive along +y, the direction in
            # which the source drives current through the gap when it delivers power
            i_loop = dx * (g.Hx[ic, jc, k_dip] - g.Hx[ic, jc, k_dip - 1] - g.Hz[ic, jc, k_dip] + g.Hz[ic - 1, jc, k_dip])
            e = np.exp(1j * w * (t - 0.5 * g.dt)) * g.dt
            iph += i_loop * e
            vph += v * np.exp(1j * w * t) * g.dt
        if verbose and s % 500 == 0:
            print(s, n_steps, flush=True)
    Tacc = ph.T
    V, I = 2 * vph / Tacc, 2 * iph / Tacc
    Z = V / I
    P = 0.5 * np.real(V * np.conj(I))
    E = centre_fields(g, ph.get("Ex"), ph.get("Ey"), ph.get("Ez"))
    sar = g.sig * np.sum(np.abs(E) ** 2, -1) / (2 * 1000.0) / P            # W/kg per W accepted
    sar_liq = np.where(g.sig > 0, sar, np.nan)
    out = dict(dx_mm=1e3 * dx, cells=nx * ny * nz, steps=n_steps, Z_in=[float(Z.real), float(Z.imag)], P_acc_per_V2=float(P))
    for mass, label in ((1e-3, "1g"), (1e-2, "10g")):
        side = (mass / 1000.0) ** (1 / 3)
        nc = max(1, int(round(side / dx)))
        out[f"psSAR_{label}"] = float(cube_average_max(sar_liq, nc))
        out[f"cube_{label}_mm"] = 1e3 * nc * dx
    out["peak_sar"] = float(np.nanmax(sar_liq))
    if phH is not None:
        Ec = {"x": ph.get("Ex"), "y": ph.get("Ey"), "z": ph.get("Ez")}
        Hc = {"x": phH.get("Hx"), "y": phH.get("Hy"), "z": phH.get("Hz")}
        # conduction loss on the E edges, with sigma averaged onto each edge as in the update equations
        p_abs_edge = 0.0
        for c, axes in (("x", (1, 2)), ("y", (0, 2)), ("z", (0, 1))):
            se = g.sig.copy()
            for a_ in axes:
                se = 0.5 * (se + np.roll(se, 1, axis=a_))
            p_abs_edge += 0.5 * float(np.sum(se * np.abs(Ec[c]) ** 2)) * dx ** 3
        p_abs_centre = 0.5 * float(np.sum(g.sig * np.sum(np.abs(E) ** 2, -1))) * dx ** 3
        boxes = {}
        for d in (3, 6):
            b = npml + d
            box = ((b, nx - b), (b, ny - b), (b, nz - b))
            boxes[f"pml_plus_{d}_cells"] = box_flux(Ec, Hc, box, dx)
        p_out = boxes["pml_plus_3_cells"]
        out["power_balance"] = dict(accepted_W=float(P), absorbed_in_liquid_edges_W=p_abs_edge,
                                    absorbed_in_liquid_cell_centres_W=p_abs_centre, leaving_box_W=boxes,
                                    absorbed_fraction=p_abs_edge / float(P), leaving_fraction=p_out / float(P),
                                    closure_rel=(p_abs_edge + p_out) / float(P) - 1.0)
    return out


def box_flux(E, H, box, dx):
    """Time-averaged power 0.5 Re(E x H*) leaving a box whose faces lie on E-node planes.

    On a face normal to n at E-node index k, a tangential E_t (edge, half-integer in t) and the H_u that pairs with it
    (u the other tangential axis) share their t and u positions; H_u sits half a cell either side of the face, so it is
    averaged over the two planes k - 1 and k. Integration: midpoint in t, trapezoid in u.
    """
    ax = {"x": 0, "y": 1, "z": 2}
    total = 0.0
    for n, (t, u) in {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}.items():
        # S_n = E_t H_u - E_u H_t for the cyclic triple (n, t, u)
        for side, k in ((-1, box[ax[n]][0]), (1, box[ax[n]][1])):
            flux = 0.0
            for (ea, ha, sgn) in ((t, u, 1.0), (u, t, -1.0)):
                sl = [slice(None)] * 3
                sl[ax[n]] = k
                sl_m = list(sl); sl_m[ax[n]] = k - 1
                e = E[ea][tuple(sl)]
                h = 0.5 * (H[ha][tuple(sl)] + H[ha][tuple(sl_m)])
                # remaining 2-D arrays are indexed by the two tangential axes in increasing axis order
                axes2 = [a for a in ("x", "y", "z") if a != n]
                w2 = []
                for a in axes2:
                    lo, hi = box[ax[a]]
                    if a == ea:                          # E edge direction: half-integer, midpoint rule
                        w = np.zeros(e.shape[axes2.index(a)]); w[lo:hi] = 1.0
                    else:                                # integer positions: trapezoid
                        w = np.zeros(e.shape[axes2.index(a)]); w[lo:hi + 1] = 1.0; w[lo] = w[hi] = 0.5
                    w2.append(w)
                wgt = np.outer(w2[0], w2[1])
                flux += sgn * 0.5 * float(np.real(np.sum(wgt * e * np.conj(h)))) * dx * dx
            total += side * flux
    return total


def cube_average_max(field, n):
    """Maximum over all n x n x n cubes lying entirely in the medium (NaN outside) of the cube mean."""
    a = np.nan_to_num(field, nan=0.0)
    m = np.isfinite(field).astype(float)
    def box(x):
        c = x.cumsum(0).cumsum(1).cumsum(2)
        c = np.pad(c, ((1, 0), (1, 0), (1, 0)))
        return (c[n:, n:, n:] - c[:-n, n:, n:] - c[n:, :-n, n:] - c[n:, n:, :-n]
                + c[:-n, :-n, n:] + c[:-n, n:, :-n] + c[n:, :-n, :-n] - c[:-n, :-n, :-n])
    s, cnt = box(a), box(m)
    full = cnt >= n ** 3 - 0.5
    return (s[full] / n ** 3).max()
