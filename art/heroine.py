"""After Ash — procedural heroine asset studio.

Executed ONLY by the GitHub Actions Blender job (bpy==4.3.0 on ubuntu-24.04).
Never run Blender locally.

Coordinate contract (matches native/src/scene/figure.cpp):
  right-handed, metres, +Y up, GL_CCW, figure front = -Z, sole at y = 0,
  height 1.70-1.74 m, contrapposto stance (weight on +X leg, hip/shoulder twist).
  Facing -Z, world +X is screen LEFT from a front camera at -Z, and world -X
  is screen RIGHT. Therefore the crimson scarf streams toward +X and the sword
  held in the -X hand angles down toward -X (screen right).

Exports:
  out/heroine.glb              glTF 2.0 binary, PBR, coordinates preserved (export_yup=False)
  out/heroine.blend            editable Blender scene
  out/heroine_manifest.json    bounds, part/tri counts, materials, conventions
  out/heroine_front.png        4-view Cycles CPU studio previews
  out/heroine_three_quarter.png
  out/heroine_side.png
  out/heroine_back.png
"""
from __future__ import annotations

import json
import math
import random
from math import cos, pi, sin, sqrt
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

SEED = 20261228

# ----------------------------------------------------------------------------
# Rig / pose frame (figure space, identical joint heights to figure.cpp)
# ----------------------------------------------------------------------------
WAIST = Vector((0.0, 0.98, 0.0))
HEAD_PIVOT = Vector((0.0, 1.50, 0.0))
R_UPPER = Matrix.Rotation(0.12, 4, 'Y') @ Matrix.Rotation(0.045, 4, 'Z')
R_UP3 = R_UPPER.to_3x3()


def U(p):
    """Contrapposto upper-body transform (pivot at the waist, hips counter-twist)."""
    p = Vector(p)
    return WAIST + (R_UP3 @ (p - WAIST))


def H(p):
    """Head-local coordinates (origin at head pivot y=1.50, face front -Z)."""
    return U(HEAD_PIVOT + Vector(p))


def uvec(p):
    """Rotate a direction vector into the upper-body frame."""
    return (R_UP3 @ Vector(p)).normalized()


# ----------------------------------------------------------------------------
# Mesh construction: every part is a closed, tapered loft (never a raw box)
# ----------------------------------------------------------------------------
def ellipse_ring(center, u, v, ru, rv, n=10, phase=0.0):
    return [
        center + u * (ru * cos(2 * pi * k / n + phase))
               + v * (rv * sin(2 * pi * k / n + phase))
        for k in range(n)
    ]


def _cr(p0, p1, p2, p3, t):
    """Catmull-Rom interpolation (scalars or Vectors)."""
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)


def smooth_stations(stations, subdiv=3):
    """Resample (center, half_width, half_thickness) stations along a curved spine."""
    if subdiv <= 1 or len(stations) < 3:
        return list(stations)
    n = len(stations)
    out = []
    for i in range(n - 1):
        a, b = stations[max(0, i - 1)], stations[i]
        c, d = stations[i + 1], stations[min(n - 1, i + 2)]
        for j in range(subdiv):
            t = j / subdiv
            p = _cr(Vector(a[0]), Vector(b[0]), Vector(c[0]), Vector(d[0]), t)
            rw = max(_cr(a[1], b[1], c[1], d[1], t), 0.0006)
            rt = max(_cr(a[2], b[2], c[2], d[2], t), 0.0006)
            out.append((p, rw, rt))
    out.append(tuple(stations[-1]))
    return out


def path_shell(stations, width_axis, n=10, subdiv=1, pleats=0, pleat_depth=0.0):
    """Smooth tapered elliptical loft along a curved centerline.

    stations: [(center: Vector, half_width: float, half_thickness: float), ...]
    width_axis: preferred direction of the ellipse's wide axis.
    subdiv > 1 resamples the spine with Catmull-Rom for continuous organic lofts;
    pleats > 0 adds gentle longitudinal cloth fold ridges across the wide axis.
    """
    stations = smooth_stations(stations, subdiv)
    rings = []
    count = len(stations)
    w0 = Vector(width_axis)
    for i, (c, ru, rv) in enumerate(stations):
        c = Vector(c)
        if i == 0:
            t = (Vector(stations[1][0]) - c).normalized()
        elif i == count - 1:
            t = (c - Vector(stations[-2][0])).normalized()
        else:
            t = (Vector(stations[i + 1][0]) - Vector(stations[i - 1][0])).normalized()
        u = w0 - t * w0.dot(t)
        if u.length < 1e-5:
            alt = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            u = alt - t * alt.dot(t)
        u.normalize()
        v = t.cross(u).normalized()
        ring = ellipse_ring(c, u, v, max(ru, 0.0006), max(rv, 0.0006), n)
        if pleats and pleat_depth:
            for k in range(n):
                th = 2 * pi * k / n
                x = ru * cos(th)
                fold = 1.0 + pleat_depth * cos(pleats * pi * (x / max(ru, 1e-6))) * abs(sin(th))
                ring[k] = c + u * x + v * (rv * sin(th) * fold)
        rings.append(ring)
    return (rings, False)


def vertical_shell(sections, n=12, transform=None, folds=0.0):
    """Loft horizontal elliptical rings: (x, y, z, rx, rz, yaw)."""
    rings = []
    for x, y, z, rx, rz, yaw in sections:
        c = Vector((x, y, z))
        u = Vector((cos(yaw), 0, sin(yaw)))
        v = Vector((sin(yaw), 0, -cos(yaw)))  # u x v = +Y, matching ascending sections
        ring = ellipse_ring(c, u, v, max(rx, 0.0006), max(rz, 0.0006), n)
        if folds:
            for k in range(n):
                fac = 1.0 + folds * sin(3 * (2 * pi * k / n) + 2.1 * y)
                ring[k] = c + (ring[k] - c) * fac
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def cloth_band_shell(center, rx, rz, half_radial, half_height,
                     n_ring=20, n_tube=8, transform=None, tilt=(0, 0, 0),
                     wave=0.005, phase=0.0):
    """Flattened, softly undulating cloth loop (scarf wrap — not a round torus)."""
    c0 = Vector(center)
    tilt_m = (Matrix.Rotation(tilt[0], 3, 'X')
              @ Matrix.Rotation(tilt[1], 3, 'Y')
              @ Matrix.Rotation(tilt[2], 3, 'Z'))
    rings = []
    for i in range(n_ring):
        a = 2 * pi * i / n_ring
        c = c0 + tilt_m @ Vector((rx * cos(a), wave * sin(2 * a + phase), rz * sin(a)))
        radial = (tilt_m @ Vector((cos(a), 0, sin(a)))).normalized()
        up = (tilt_m @ Vector((0, 1, 0))).normalized()
        # radial x up = loop tangent -> outward quad winding
        rings.append(ellipse_ring(c, radial, up, half_radial, half_height, n_tube))
    if transform is not None:
        rings = [[transform(p) for p in ring] for ring in rings]
    return (rings, True)


def torus_shell(center, rx, rz, tube, n_ring=18, n_tube=6, transform=None, tilt=(0, 0, 0)):
    """Closed elliptical belt / collar / cuff ring lying in the XZ plane."""
    c0 = Vector(center)
    tilt_m = Matrix.Rotation(tilt[0], 3, 'X') @ Matrix.Rotation(tilt[1], 3, 'Y') @ Matrix.Rotation(tilt[2], 3, 'Z')
    rings = []
    for i in range(n_ring):
        a = 2 * pi * i / n_ring
        c = c0 + tilt_m @ Vector((rx * cos(a), 0, rz * sin(a)))
        radial = (tilt_m @ Vector((cos(a), 0, sin(a)))).normalized()
        up = (tilt_m @ Vector((0, 1, 0))).normalized()
        ring = ellipse_ring(c, radial, up, tube, tube, n_tube)
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, True)


def ellipsoid_shell(center, radii, transform=None, n=10, rows=7):
    """Closed faceted-smooth ellipsoid with tiny polar caps (no degenerate poles)."""
    c0 = Vector(center)
    rx, ry, rz = radii
    rings = []
    for j in range(rows + 1):
        t = -pi / 2 + 0.08 + (pi - 0.16) * j / rows
        z = rz * sin(t)
        r = cos(t)
        ring = [
            c0 + Vector((rx * r * cos(2 * pi * k / n), ry * sin(t), rz * r * sin(2 * pi * k / n)))
            for k in range(n)
        ]
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def box_shell(center, half, chamfer=0.22, n_steps=3, transform=None):
    """Soft chamfered leather pouch / buckle-bar loft along Y (not a sharp box)."""
    c0 = Vector(center)
    hx, hy, hz = half
    q = chamfer
    outline = [
        Vector((hx, 0, hz * (1 - q))), Vector((hx * (1 - q), 0, hz)),
        Vector((-hx * (1 - q), 0, hz)), Vector((-hx, 0, hz * (1 - q))),
        Vector((-hx, 0, -hz * (1 - q))), Vector((-hx * (1 - q), 0, -hz)),
        Vector((hx * (1 - q), 0, -hz)), Vector((hx, 0, -hz * (1 - q))),
    ]
    rings = []
    for j in range(n_steps):
        f = -1.0 + 2.0 * j / (n_steps - 1)
        swell = 1.0 - 0.08 * f * f
        ring = [c0 + Vector((p.x * swell, hy * f, p.z * swell)) for p in outline]
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def make_shells(name, shells, material, smooth=True):
    """Build one closed manifold mesh object from one or more lofted shells.

    Winding: ring vertices run counterclockwise around the centreline tangent T
    (u x v = T). Each side quad (a, b, c, d) with a=ring[i][k], b=ring[i][k+1],
    c=ring[i+1][k+1], d=ring[i+1][k] has normal (b-a) x (d-a) = T_u x T, which
    points outward; caps close the ends. No bmesh dependency (pip bpy wheel does
    not expose the bmesh module).
    """
    verts, faces = [], []
    for rings, closed_loop in shells:
        n = len(rings[0])
        start = len(verts)
        for ring in rings:
            verts.extend(tuple(p) for p in ring)
        spans = len(rings) if closed_loop else len(rings) - 1
        for i in range(spans):
            i1 = (i + 1) % len(rings)
            o0, o1 = start + i * n, start + i1 * n
            for k in range(n):
                k1 = (k + 1) % n
                faces.append((o0 + k, o0 + k1, o1 + k1, o1 + k))
        if not closed_loop:
            faces.append(tuple(start + k for k in range(n - 1, -1, -1)))
            last = start + (len(rings) - 1) * n
            faces.append(tuple(last + k for k in range(n)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    return obj


# ----------------------------------------------------------------------------
# Clean PBR material palette (engine supplies the lighting; albedo only)
# ----------------------------------------------------------------------------
def srgb_hex(hexcode):
    def conv(v):
        c = v / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(conv(int(hexcode[i:i + 2], 16)) for i in (0, 2, 4))


def make_material(name, hexcode, roughness=0.6, metallic=0.0):
    rgb = srgb_hex(hexcode)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*rgb, 1.0)
    bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0)
    bs.inputs['Roughness'].default_value = roughness
    bs.inputs['Metallic'].default_value = metallic
    return m


def palette():
    return {
        'coat': make_material('CoatCharcoal', '24272d', 0.72, 0.04),
        'coatSlate': make_material('CoatSlate', '363b43', 0.68, 0.05),
        'coatDark': make_material('CoatNearBlack', '171a1f', 0.76, 0.03),
        'cloth': make_material('Undersuit', '1c1f24', 0.78, 0.0),
        'leather': make_material('LeatherDark', '2d2622', 0.52, 0.03),
        'strap': make_material('LeatherStrap', '4b392c', 0.58, 0.02),
        'boot': make_material('BootLeather', '292423', 0.48, 0.04),
        'sole': make_material('BootSole', '151618', 0.80, 0.0),
        'scarf': make_material('ScarfCrimson', 'a8232b', 0.86, 0.0),
        'scarfShade': make_material('ScarfFold', '831b22', 0.88, 0.0),
        'hair': make_material('HairDark', '16171c', 0.42, 0.05),
        'skin': make_material('SkinPale', 'dcc0b0', 0.64, 0.0),
        'skinShade': make_material('SkinShade', 'c3a191', 0.70, 0.0),
        'eyeWhite': make_material('EyeSclera', 'efeae4', 0.24, 0.0),
        'eyeIris': make_material('EyeIris', '171a21', 0.22, 0.0),
        'lip': make_material('LipRose', '955156', 0.48, 0.0),
        'iron': make_material('IronDark', '252930', 0.38, 0.86),
        'steel': make_material('SteelEdge', '78818c', 0.26, 0.90),
        'brass': make_material('BrassTrim', 'a58049', 0.34, 0.85),
    }


# ----------------------------------------------------------------------------
# Heroine construction
# ----------------------------------------------------------------------------
def buckle_shells(center, w, h, d, bar, transform=None):
    """Four tapered bars + central prong: a real open brass buckle frame."""
    c0 = Vector(center)
    shells = []
    for off in ((0, (h - bar) * 0.5, 0), (0, -(h - bar) * 0.5, 0)):
        shells.append(box_shell(c0 + Vector(off), (w * 0.5, d * 0.5, bar * 0.5), 0.3, 2, transform))
    for off in ((-(w - bar) * 0.5, 0, 0), ((w - bar) * 0.5, 0, 0)):
        shells.append(box_shell(c0 + Vector(off), (bar * 0.5, d * 0.5, h * 0.5), 0.3, 2, transform))
    shells.append(box_shell(c0 + Vector((0, 0, -d * 0.2)), (w * 0.26, d * 0.3, bar * 0.35), 0.3, 2, transform))
    return shells


def build_heroine(out: Path, quality: str = 'final') -> dict:
    rng = random.Random(SEED)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    M = palette()
    parts = []

    def add(name, shells, mat, smooth=True):
        obj = make_shells(name, shells, mat, smooth=smooth)
        parts.append(obj)
        return obj

    # --- Skeleton joint positions (posed contrapposto, figure space) ---------
    # Weight on the +X (screen-left) leg; -X (screen-right) leg steps forward.
    hip_r = Vector((0.078, 0.880, 0.005))      # planted leg
    knee_r = Vector((0.090, 0.462, 0.015))
    ankle_r = Vector((0.096, 0.078, 0.018))
    hip_l = Vector((-0.078, 0.880, -0.005))    # forward leg
    knee_l = Vector((-0.100, 0.465, -0.075))
    ankle_l = Vector((-0.110, 0.080, -0.125))

    shoulder_r = U((0.185, 1.400, 0.000))      # +X / screen-left arm (free)
    shoulder_l = U((-0.185, 1.400, 0.000))     # -X / screen-right arm (sword)
    elbow_r = U((0.208, 1.145, -0.022))
    elbow_l = U((-0.212, 1.145, -0.042))
    hand_r = elbow_r + Vector((0.032, -0.250, -0.082))
    hand_l = elbow_l + Vector((-0.082, -0.248, -0.168))

    sword_dir = Vector((-0.56, -0.78, -0.28)).normalized()  # ~36 deg down-right on screen
    sword_width = (Vector((1, 0, 0)) - sword_dir * sword_dir.x).normalized()
    sword_norm = sword_dir.cross(sword_width).normalized()

    # --- 1. Tailored charcoal coat body -------------------------------------
    # Hourglass bodice with sloped shoulders and subtle vertical cloth creases;
    # 10 sculpted rings instead of a straight cylinder.
    add('CoatBody', [vertical_shell([
        (0.000, 0.900, 0.004, 0.112, 0.088, 0.0),
        (0.000, 0.945, 0.002, 0.116, 0.090, 0.0),
        (0.000, 0.995, -0.002, 0.105, 0.085, 0.0),   # pinched waist
        (0.000, 1.055, -0.004, 0.113, 0.090, 0.0),
        (0.000, 1.140, -0.006, 0.129, 0.098, 0.0),
        (0.000, 1.230, -0.006, 0.145, 0.104, 0.0),
        (0.000, 1.310, -0.004, 0.156, 0.106, 0.0),   # chest
        (0.000, 1.375, 0.000, 0.162, 0.100, 0.0),   # sloped shoulder shelf
        (0.000, 1.410, 0.004, 0.138, 0.092, 0.0),
        (0.000, 1.432, 0.006, 0.086, 0.074, 0.0),
    ], n=16, transform=U, folds=0.020)], M['coatSlate'])
    # Low, flattened shoulder pads buried under the yoke + continuous sleeve roots
    add('CoatShoulders', [
        ellipsoid_shell((0.150, 1.394, 0.002), (0.056, 0.034, 0.064), U, n=12, rows=6),
        ellipsoid_shell((-0.150, 1.394, 0.002), (0.056, 0.034, 0.064), U, n=12, rows=6),
    ], M['coatSlate'])
    yoke_shells = []
    for s in (-1, 1):
        yoke_shells.append(path_shell([
            (U((s * 0.055, 1.440, 0.012)), 0.026, 0.012),
            (U((s * 0.115, 1.434, -0.008)), 0.032, 0.013),
            (U((s * 0.170, 1.412, -0.012)), 0.028, 0.012),
            (U((s * 0.202, 1.386, 0.002)), 0.012, 0.008),
        ], uvec((0, 0, 1)), n=8, subdiv=3))
    add('ShoulderYoke', yoke_shells, M['coat'])

    # Near-black contoured front vest with soft dart folds + central zipper placket
    wx = uvec((1, 0, 0))
    add('FrontVest', [path_shell([
        (U((0.000, 1.412, -0.088)), 0.066, 0.012),
        (U((0.000, 1.330, -0.105)), 0.070, 0.012),
        (U((0.000, 1.230, -0.111)), 0.062, 0.011),
        (U((0.000, 1.110, -0.100)), 0.049, 0.010),
        (U((0.000, 1.000, -0.090)), 0.045, 0.010),
        (U((0.000, 0.925, -0.084)), 0.052, 0.009),
    ], wx, n=10, subdiv=3, pleats=1, pleat_depth=0.14)], M['coatDark'])
    add('ZipperSeam', [path_shell([
        (U((0.000, 1.370, -0.105)), 0.0030, 0.0028),
        (U((0.000, 1.190, -0.120)), 0.0028, 0.0026),
        (U((0.000, 0.960, -0.103)), 0.0022, 0.0022),
    ], wx, n=6, subdiv=3)], M['leather'])
    # Tailored dart seams on the front vest
    add('VestDarts', [path_shell([
        (U((s * 0.046, 1.310, -0.106)), 0.0018, 0.0016),
        (U((s * 0.032, 1.170, -0.108)), 0.0016, 0.0015),
        (U((s * 0.028, 1.020, -0.097)), 0.0014, 0.0014),
    ], wx, n=6, subdiv=3) for s in (-1, 1)], M['strap'])

    # Softer curved lapel leaves forming the front V, with stitched edging
    lapel_shells, piping_shells = [], []
    for s in (-1, 1):
        stations = [
            (U((s * 0.118, 1.425, -0.084)), 0.028, 0.010),
            (U((s * 0.102, 1.355, -0.108)), 0.030, 0.009),
            (U((s * 0.072, 1.275, -0.119)), 0.024, 0.008),
            (U((s * 0.034, 1.205, -0.120)), 0.014, 0.006),
            (U((s * 0.012, 1.160, -0.116)), 0.003, 0.003),
        ]
        lapel_shells.append(path_shell(stations, wx, n=8, subdiv=3))
        piping_shells.append(path_shell([
            (p + uvec((0, 0, -1)) * 0.007, 0.0014, 0.0014) for p, _, _ in stations
        ], wx, n=6, subdiv=3))
    add('Lapels', lapel_shells, M['coat'])
    add('LapelPiping', piping_shells, M['strap'])

    # High stand collar + open hood behind the neck
    add('Collar', [torus_shell(U((0.000, 1.438, -0.005)), 0.072, 0.068, 0.017,
                               n_ring=16, n_tube=6, transform=U, tilt=(0.12, 0, 0))],
        M['coatDark'])
    add('HoodBack', [path_shell([
        (U((0.000, 1.448, 0.055)), 0.100, 0.024),
        (U((0.010, 1.420, 0.125)), 0.120, 0.022),
        (U((0.035, 1.350, 0.170)), 0.105, 0.014),
        (U((0.060, 1.280, 0.190)), 0.050, 0.008),
    ], wx, n=10)], M['coatDark'])

    # Shoulder epaulettes with brass studs
    ep_shells, stud_shells = [], []
    for s in (-1, 1):
        ep_shells.append(path_shell([
            (U((s * 0.195, 1.425, -0.030)), 0.036, 0.010),
            (U((s * 0.150, 1.440, -0.015)), 0.038, 0.010),
            (U((s * 0.095, 1.436, 0.010)), 0.032, 0.009),
        ], uvec((0, 0, 1)), n=8))
        stud_shells.append(ellipsoid_shell(U((s * 0.170, 1.448, -0.028)),
                                           (0.008, 0.006, 0.008), U, n=8, rows=5))
    add('Epaulettes', ep_shells, M['coatDark'])
    add('EpauletteStuds', stud_shells, M['brass'])

    # --- 2. Double belt, buckles, pouches, small field pack ------------------
    add('Waistband', [torus_shell(U((0.000, 0.995, 0.000)), 0.118, 0.094, 0.013,
                                  n_ring=18, n_tube=6, transform=U)], M['coatDark'])
    add('DoubleBelt', [
        torus_shell(U((0.000, 1.022, 0.000)), 0.122, 0.098, 0.0085, 18, 6, U),
        torus_shell(U((0.000, 0.978, 0.000)), 0.120, 0.096, 0.0085, 18, 6, U),
        box_shell(U((0.062, 0.940, -0.104)), (0.008, 0.036, 0.005), 0.3, 3, U),
    ], M['strap'])
    add('BeltBuckles',
        buckle_shells(U((0.000, 1.022, -0.106)), 0.042, 0.026, 0.011, 0.005, U)
        + buckle_shells(U((0.000, 0.978, -0.104)), 0.042, 0.026, 0.011, 0.005, U),
        M['brass'])
    pouch_shells, trim_shells = [], []
    for px, py, pz, sx, sy, sz in [
        (-0.140, 0.985, -0.005, 0.030, 0.042, 0.023),
        (0.140, 0.985, -0.005, 0.030, 0.042, 0.023),
        (-0.100, 0.960, -0.085, 0.022, 0.032, 0.018),
    ]:
        pouch_shells.append(box_shell(U((px, py, pz)), (sx, sy, sz), 0.22, 3, U))
        pouch_shells.append(box_shell(U((px, py + sy * 0.65, pz - sz * 0.25)),
                                      (sx * 0.98, 0.008, sz * 1.05), 0.22, 2, U))
        trim_shells.append(ellipsoid_shell(U((px, py + sy * 0.65, pz - sz * 1.30)),
                                           (0.004, 0.004, 0.003), U, n=6, rows=4))
    add('HipPouches', pouch_shells, M['leather'])
    add('PouchRivets', trim_shells, M['brass'])
    add('BackBedroll', [
        path_shell([
            (U((-0.095, 1.230, 0.125)), 0.046, 0.046),
            (U((0.000, 1.230, 0.130)), 0.048, 0.048),
            (U((0.095, 1.230, 0.125)), 0.046, 0.046),
        ], uvec((0, 1, 0)), n=10),
        ellipsoid_shell(U((0.000, 1.060, 0.145)), (0.095, 0.120, 0.048), U, n=10, rows=6),
    ], M['leather'])
    add('Canteen', [
        vertical_shell([
            (0.175, 0.950, 0.100, 0.030, 0.030, 0),
            (0.175, 1.020, 0.100, 0.033, 0.033, 0),
            (0.175, 1.045, 0.100, 0.014, 0.014, 0),
        ], n=10, transform=U),
    ], M['iron'])

    # --- 3. Split coat tails + wind-raked pleated cloak drapes ---------------
    # Curved centerlines, 6 stations resampled along a smooth spine, and subtle
    # longitudinal pleats give continuous draped cloth instead of stiff boards.
    coat_tail_shells = [
        path_shell([
            (U((-0.088, 1.010, -0.050)), 0.028, 0.011),
            (U((-0.104, 0.915, -0.060)), 0.034, 0.010),
            (U((-0.122, 0.805, -0.072)), 0.042, 0.009),
            (U((-0.134, 0.695, -0.080)), 0.046, 0.008),
            (U((-0.122, 0.610, -0.074)), 0.038, 0.006),
            (U((-0.105, 0.555, -0.066)), 0.018, 0.004),
        ], wx, n=12, subdiv=3, pleats=2, pleat_depth=0.28),
        path_shell([
            (U((0.088, 1.010, -0.050)), 0.028, 0.011),
            (U((0.108, 0.910, -0.062)), 0.035, 0.010),
            (U((0.128, 0.790, -0.074)), 0.043, 0.009),
            (U((0.142, 0.670, -0.080)), 0.047, 0.008),
            (U((0.155, 0.585, -0.074)), 0.036, 0.006),
            (U((0.166, 0.525, -0.064)), 0.016, 0.004),
        ], wx, n=12, subdiv=3, pleats=2, pleat_depth=0.28),
        path_shell([
            (U((-0.020, 1.010, 0.080)), 0.060, 0.012),
            (U((0.000, 0.875, 0.100)), 0.070, 0.011),
            (U((0.030, 0.740, 0.120)), 0.082, 0.010),
            (U((0.068, 0.600, 0.140)), 0.090, 0.008),
            (U((0.105, 0.490, 0.158)), 0.075, 0.006),
            (U((0.135, 0.425, 0.170)), 0.036, 0.004),
        ], wx, n=12, subdiv=3, pleats=3, pleat_depth=0.30),
    ]
    add('CoatTails', coat_tail_shells, M['coatDark'])
    add('CloakDrapes', [
        path_shell([
            (U((-0.095, 1.400, 0.108)), 0.022, 0.008),
            (U((-0.072, 1.215, 0.138)), 0.028, 0.008),
            (U((-0.030, 1.020, 0.176)), 0.034, 0.007),
            (U((0.015, 0.820, 0.212)), 0.038, 0.006),
            (U((0.055, 0.650, 0.240)), 0.030, 0.005),
            (U((0.075, 0.545, 0.255)), 0.012, 0.003),
        ], wx, n=10, subdiv=3, pleats=2, pleat_depth=0.26),
        path_shell([
            (U((0.000, 1.400, 0.118)), 0.024, 0.008),
            (U((0.035, 1.205, 0.158)), 0.032, 0.008),
            (U((0.080, 1.000, 0.205)), 0.038, 0.007),
            (U((0.135, 0.790, 0.248)), 0.042, 0.006),
            (U((0.180, 0.610, 0.278)), 0.034, 0.005),
            (U((0.205, 0.500, 0.292)), 0.014, 0.003),
        ], wx, n=10, subdiv=3, pleats=2, pleat_depth=0.26),
        path_shell([
            (U((0.085, 1.395, 0.118)), 0.020, 0.008),
            (U((0.120, 1.205, 0.158)), 0.028, 0.007),
            (U((0.165, 1.010, 0.202)), 0.034, 0.007),
            (U((0.215, 0.820, 0.240)), 0.035, 0.006),
            (U((0.260, 0.665, 0.265)), 0.024, 0.004),
            (U((0.285, 0.575, 0.275)), 0.010, 0.003),
        ], wx, n=10, subdiv=3, pleats=2, pleat_depth=0.26),
    ], M['coatSlate'])
    # Coat hem piping along the flared split fronts
    add('CoatHemTrim', [path_shell([
        (U((-0.125, 0.800, -0.077)), 0.0022, 0.0020),
        (U((-0.135, 0.690, -0.083)), 0.0022, 0.0020),
        (U((-0.118, 0.590, -0.076)), 0.0020, 0.0018),
        (U((-0.102, 0.550, -0.067)), 0.0016, 0.0016),
    ], wx, n=6, subdiv=3), path_shell([
        (U((0.130, 0.780, -0.078)), 0.0022, 0.0020),
        (U((0.145, 0.660, -0.083)), 0.0022, 0.0020),
        (U((0.158, 0.575, -0.075)), 0.0020, 0.0018),
        (U((0.168, 0.520, -0.064)), 0.0016, 0.0016),
    ], wx, n=6, subdiv=3)], M['strap'])

    # --- 4. Head, V-oval face, eyes, brows, lips, ears, nose -----------------
    # All facial features are head-local (H), seated proud of the face plane.
    add('HeadFace', [vertical_shell([
        (0.000, -0.036, -0.038, 0.016, 0.020, 0),
        (0.000, -0.012, -0.030, 0.038, 0.044, 0),
        (0.000, 0.024, -0.020, 0.060, 0.064, 0),
        (0.000, 0.060, -0.010, 0.080, 0.084, 0),
        (0.000, 0.100, -0.002, 0.097, 0.102, 0),
        (0.000, 0.145, 0.002, 0.100, 0.104, 0),
        (0.000, 0.185, 0.008, 0.089, 0.095, 0),
        (0.000, 0.214, 0.012, 0.054, 0.060, 0),
        (0.000, 0.226, 0.012, 0.012, 0.014, 0),
    ], n=16, transform=H),
        ellipsoid_shell((-0.099, 0.080, 0.006), (0.012, 0.028, 0.018), H, n=8, rows=5),
        ellipsoid_shell((0.099, 0.080, 0.006), (0.012, 0.028, 0.018), H, n=8, rows=5),
        # Subtle cheekbone planes (flush with the face, not protruding bumps)
        ellipsoid_shell((-0.062, 0.064, -0.050), (0.024, 0.014, 0.010), H, n=8, rows=5),
        ellipsoid_shell((0.062, 0.064, -0.050), (0.024, 0.014, 0.010), H, n=8, rows=5),
        # Narrower nose bridge + softly flared tip and alae
        path_shell([
            (H((0.000, 0.126, -0.103)), 0.0042, 0.0050),
            (H((0.000, 0.108, -0.108)), 0.0044, 0.0058),
            (H((0.000, 0.090, -0.115)), 0.0054, 0.0072),
            (H((0.000, 0.078, -0.120)), 0.0082, 0.0084),
        ], uvec((1, 0, 0)), n=8, subdiv=3),
        ellipsoid_shell((0.000, 0.076, -0.114), (0.0080, 0.0050, 0.0065), H, n=8, rows=5),
        ellipsoid_shell((-0.007, 0.074, -0.111), (0.0040, 0.0030, 0.0032), H, n=6, rows=4),
        ellipsoid_shell((0.007, 0.074, -0.111), (0.0040, 0.0030, 0.0032), H, n=6, rows=4),
    ], M['skin'])
    # Soft facial shading: under-jaw hollow, nose sides, eyelid creases
    shade_shells = [
        ellipsoid_shell((-0.006, 0.094, -0.109), (0.0018, 0.010, 0.0015), H, n=6, rows=4),
        ellipsoid_shell((0.006, 0.094, -0.109), (0.0018, 0.010, 0.0015), H, n=6, rows=4),
        ellipsoid_shell((0.000, -0.018, -0.056), (0.032, 0.010, 0.012), H, n=8, rows=4),
    ]
    for s in (-1, 1):
        shade_shells.append(path_shell([
            (H((s * 0.020, 0.131, -0.106)), 0.0010, 0.0014),
            (H((s * 0.038, 0.133, -0.108)), 0.0012, 0.0016),
            (H((s * 0.053, 0.134, -0.103)), 0.0008, 0.0012),
        ], uvec((0, 1, 0)), n=6, subdiv=3))
    add('FaceShading', shade_shells, M['skinShade'])
    add('Neck', [vertical_shell([
        (0.000, 1.400, 0.000, 0.044, 0.043, 0),
        (0.000, 1.460, -0.002, 0.040, 0.039, 0),
        (0.000, 1.505, -0.003, 0.043, 0.042, 0),
    ], n=10, transform=U)], M['skin'])

    eye_white_shells, eye_dark_shells, catch_shells = [], [], []
    for s in (-1, 1):
        # Almond sclera, round dark iris, white catchlight
        eye_white_shells.append(ellipsoid_shell(
            (s * 0.036, 0.114, -0.105), (0.018, 0.0115, 0.0065), H, n=10, rows=6))
        eye_dark_shells.append(ellipsoid_shell(
            (s * 0.0365, 0.113, -0.1105), (0.0086, 0.0096, 0.0030), H, n=10, rows=6))
        catch_shells.append(ellipsoid_shell(
            (s * 0.0335, 0.1170, -0.1134), (0.0025, 0.0025, 0.0015), H, n=6, rows=4))
        # Winged upper lash, fine lower lash, arched angled brow
        eye_dark_shells.append(path_shell([
            (H((s * 0.017, 0.1245, -0.110)), 0.0014, 0.0020),
            (H((s * 0.036, 0.1265, -0.112)), 0.0019, 0.0024),
            (H((s * 0.052, 0.1290, -0.107)), 0.0014, 0.0019),
            (H((s * 0.060, 0.1315, -0.100)), 0.0005, 0.0010),
        ], uvec((0, 1, 0)), n=6, subdiv=3))
        eye_dark_shells.append(path_shell([
            (H((s * 0.020, 0.1035, -0.108)), 0.0008, 0.0016),
            (H((s * 0.036, 0.1030, -0.110)), 0.0011, 0.0018),
            (H((s * 0.050, 0.1045, -0.105)), 0.0007, 0.0014),
        ], uvec((0, 1, 0)), n=6))
        eye_dark_shells.append(path_shell([
            (H((s * 0.015, 0.1415, -0.099)), 0.0013, 0.0020),
            (H((s * 0.031, 0.1460, -0.097)), 0.0024, 0.0025),
            (H((s * 0.047, 0.1470, -0.092)), 0.0024, 0.0024),
            (H((s * 0.060, 0.1435, -0.086)), 0.0014, 0.0018),
        ], uvec((0, 1, 0)), n=6))
        eye_dark_shells.append(ellipsoid_shell(
            (s * 0.007, 0.071, -0.116), (0.0025, 0.0015, 0.0015), H, n=6, rows=4))
    add('EyeSclera', eye_white_shells, M['eyeWhite'])
    add('EyesIrisBrows', eye_dark_shells, M['eyeIris'])
    add('EyeCatchlights', catch_shells, M['eyeWhite'])
    add('Lips', [
        path_shell([
            (H((-0.018, 0.050, -0.094)), 0.0013, 0.0018),
            (H((-0.006, 0.0475, -0.099)), 0.0026, 0.0024),
            (H((0.006, 0.0475, -0.099)), 0.0026, 0.0024),
            (H((0.018, 0.050, -0.094)), 0.0013, 0.0018),
        ], uvec((0, 1, 0)), n=6),
        ellipsoid_shell((0.000, 0.040, -0.096), (0.012, 0.0035, 0.0035), H, n=8, rows=4),
    ], M['lip'])

    # --- 5. Dark wind-swept hair: crown + bangs + tapered locks + braid -----
    hair_shells = [
        ellipsoid_shell((0.000, 0.112, 0.030), (0.118, 0.124, 0.118), H, n=14, rows=8),
        ellipsoid_shell((-0.012, 0.200, -0.022), (0.104, 0.036, 0.074), H, n=12, rows=6),
    ]
    hair_w = uvec((0, 1, 0))
    # 7 diagonal staggered bangs: central samples stay above brows (y >= .146)
    bang_specs = [
        [(-0.055, 0.210, -0.058, .012, .008), (-0.015, 0.196, -0.092, .014, .007),
         (0.018, 0.181, -0.101, .010, .006), (0.048, 0.167, -0.095, .006, .005),
         (0.065, 0.155, -0.085, .0015, .0025)],
        [(-0.070, 0.204, -0.054, .013, .008), (-0.025, 0.194, -0.092, .015, .007),
         (0.020, 0.179, -0.102, .010, .006), (0.060, 0.163, -0.094, .006, .005),
         (0.088, 0.140, -0.078, .0015, .0025)],
        [(-0.080, 0.198, -0.045, .014, .009), (-0.030, 0.187, -0.088, .015, .008),
         (0.030, 0.171, -0.100, .011, .007), (0.080, 0.149, -0.088, .007, .005),
         (0.112, 0.112, -0.068, .0035, .004), (0.128, 0.082, -0.052, .0012, .002)],
        [(-0.045, 0.214, -0.040, .013, .008), (0.005, 0.204, -0.086, .014, .007),
         (0.055, 0.184, -0.096, .010, .006), (0.096, 0.156, -0.078, .005, .004),
         (0.120, 0.136, -0.064, .0012, .0025)],
        [(-0.035, 0.192, -0.080, .009, .006), (0.005, 0.183, -0.102, .010, .006),
         (0.035, 0.169, -0.104, .007, .005), (0.058, 0.156, -0.096, .004, .004),
         (0.070, 0.148, -0.088, .0012, .002)],
        [(0.010, 0.209, -0.070, .011, .007), (-0.035, 0.199, -0.098, .012, .007),
         (-0.070, 0.185, -0.090, .008, .006), (-0.092, 0.169, -0.072, .0015, .0025)],
        [(-0.065, 0.216, -0.010, .015, .009), (0.010, 0.212, -0.030, .016, .008),
         (0.080, 0.198, -0.040, .012, .007), (0.140, 0.172, -0.030, .006, .004),
         (0.178, 0.152, -0.020, .0015, .0025)],
    ]
    for spec in bang_specs:
        hair_shells.append(path_shell(
            [(H((x, y, z)), w, t) for x, y, z, w, t in spec], hair_w, n=8, subdiv=3))
    # Wind-swept tapered locks streaming toward +X (screen LEFT); curved,
    # staggered lengths and drooping tips instead of uniform rigid spikes.
    wind_specs = [
        [(-0.075, 0.196, -0.030, .020, .012), (0.000, 0.200, -0.055, .022, .011),
         (0.075, 0.190, -0.044, .016, .009), (0.125, 0.168, -0.024, .009, .006),
         (0.150, 0.140, -0.015, .0015, .002)],
        [(-0.060, 0.182, -0.062, .016, .011), (0.010, 0.188, -0.080, .018, .010),
         (0.068, 0.176, -0.064, .013, .008), (0.112, 0.154, -0.040, .007, .005),
         (0.132, 0.128, -0.028, .0015, .002)],
        [(-0.090, 0.168, -0.040, .018, .012), (-0.020, 0.180, -0.072, .017, .010),
         (0.040, 0.172, -0.066, .012, .008), (0.088, 0.152, -0.046, .007, .005),
         (0.108, 0.118, -0.030, .0015, .002)],
        [(0.078, 0.178, -0.035, .020, .012), (0.140, 0.168, -0.015, .018, .010),
         (0.192, 0.142, 0.010, .012, .007), (0.222, 0.110, 0.026, .006, .004),
         (0.236, 0.078, 0.032, .0015, .002)],
        [(-0.020, 0.202, 0.045, .020, .013), (0.060, 0.200, 0.050, .020, .011),
         (0.122, 0.186, 0.068, .014, .008), (0.165, 0.158, 0.080, .007, .005),
         (0.188, 0.130, 0.088, .0015, .002)],
        [(0.082, 0.098, -0.035, .017, .012), (0.138, 0.070, -0.018, .015, .010),
         (0.185, 0.035, 0.006, .010, .007), (0.212, -0.006, 0.020, .003, .003)],
        [(0.040, 0.126, 0.090, .019, .013), (0.110, 0.098, 0.104, .017, .011),
         (0.170, 0.062, 0.118, .011, .007), (0.205, 0.022, 0.130, .003, .003)],
        [(-0.105, 0.160, -0.018, .012, .009), (-0.040, 0.178, -0.048, .013, .008),
         (0.028, 0.170, -0.052, .010, .007), (0.075, 0.146, -0.036, .004, .003)],
    ]
    for spec in wind_specs:
        hair_shells.append(path_shell(
            [(H((x, y, z)), w, t) for x, y, z, w, t in spec], hair_w, n=8, subdiv=3))
    # Cheek-framing curtains strictly outside |x| >= .080 (never cover eyes)
    for s in (-1, 1):
        hair_shells.append(path_shell([
            (H((s * 0.100, 0.125, -0.035)), 0.021, 0.013),
            (H((s * 0.104, 0.025, -0.040)), 0.020, 0.012),
            (H((s * 0.098, -0.075, -0.028)), 0.014, 0.009),
            (H((s * 0.085, -0.162, -0.003)), 0.003, 0.005),
        ], uvec((1, 0, 0)), n=8, subdiv=3))
        hair_shells.append(path_shell([
            (H((s * 0.095, 0.100, -0.032)), 0.016, 0.011),
            (H((s * 0.104, 0.035, -0.038)), 0.014, 0.010),
            (H((s * 0.096, -0.042, -0.020)), 0.009, 0.007),
            (H((s * 0.080, -0.118, 0.005)), 0.003, 0.003),
        ], uvec((1, 0, 0)), n=8, subdiv=3))
        # Short face-framing strands curving inward along the jaw
        hair_shells.append(path_shell([
            (H((s * 0.105, 0.135, -0.020)), 0.010, 0.007),
            (H((s * 0.112, 0.075, -0.024)), 0.009, 0.006),
            (H((s * 0.104, 0.010, -0.024)), 0.006, 0.005),
            (H((s * 0.088, -0.048, -0.014)), 0.0015, 0.002),
        ], uvec((1, 0, 0)), n=8, subdiv=3))
    # Back locks + low tied braid sweeping toward +X
    for s in (-1, 1):
        hair_shells.append(path_shell([
            (H((s * 0.058, 0.115, 0.095)), 0.044, 0.014),
            (H((s * 0.065, 0.000, 0.115)), 0.050, 0.013),
            (H((s * 0.088, -0.120, 0.130)), 0.036, 0.010),
            (H((s * 0.105, -0.190, 0.135)), 0.006, 0.006),
        ], uvec((1, 0, 0)), n=8, subdiv=3))
    hair_shells.append(path_shell([
        (H((0.012, 0.058, 0.105)), 0.021, 0.015),
        (H((0.075, 0.032, 0.125)), 0.024, 0.014),
        (H((0.145, -0.004, 0.140)), 0.020, 0.012),
        (H((0.210, -0.044, 0.148)), 0.012, 0.009),
        (H((0.258, -0.074, 0.145)), 0.003, 0.004),
    ], hair_w, n=8, subdiv=3))
    for x, y, z, r in [(0.058, 0.038, 0.120, 0.021), (0.112, 0.014, 0.133, 0.019),
                       (0.176, -0.024, 0.144, 0.016)]:
        hair_shells.append(ellipsoid_shell((x, y, z), (r * 1.15, r * 0.85, r * 0.9),
                                           H, n=8, rows=5))
    add('WindSweptHair', hair_shells, M['hair'])
    add('HairTie', [torus_shell((0.022, 0.050, 0.112), 0.024, 0.024, 0.005,
                                n_ring=10, n_tube=5, transform=H)], M['strap'])

    # --- 6. Crimson scarf: layered soft folded cloth + thin rippling ribbons -
    scarf_root = U((0.060, 1.448, -0.026))
    add('ScarfWrap', [
        # Three flattened, tilted, softly waved cloth bands hugging the neck
        cloth_band_shell(U((0.000, 1.458, -0.020)), 0.088, 0.080, 0.013, 0.025,
                         n_ring=22, n_tube=8, transform=U, tilt=(0.14, 0.03, 0.0),
                         wave=0.006, phase=0.4),
        cloth_band_shell(U((0.000, 1.440, -0.018)), 0.085, 0.078, 0.011, 0.021,
                         n_ring=20, n_tube=8, transform=U, tilt=(0.22, -0.05, 0.04),
                         wave=0.005, phase=1.7),
        cloth_band_shell(U((0.000, 1.422, -0.014)), 0.081, 0.074, 0.009, 0.016,
                         n_ring=20, n_tube=8, transform=U, tilt=(0.28, 0.04, -0.03),
                         wave=0.004, phase=2.5),
        # Soft asymmetric front fold draped over the collar
        path_shell([
            (U((-0.056, 1.452, -0.085)), 0.012, 0.006),
            (U((-0.018, 1.442, -0.094)), 0.016, 0.006),
            (U((0.028, 1.430, -0.088)), 0.011, 0.005),
            (U((0.062, 1.436, -0.080)), 0.002, 0.002),
        ], uvec((0, 1, 0)), n=8, subdiv=3),
    ], M['scarf'])
    add('ScarfFoldShade', [
        cloth_band_shell(U((0.000, 1.430, -0.016)), 0.078, 0.072, 0.007, 0.012,
                         n_ring=18, n_tube=6, transform=U, tilt=(0.26, 0, 0),
                         wave=0.004, phase=0.9),
    ], M['scarfShade'])
    # Two much thinner, gently rippling pointed ribbons streaming screen LEFT (+X)
    add('ScarfTails', [
        path_shell([
            (scarf_root + Vector((0.000, 0.000, 0.000)), 0.015, 0.0038),
            (scarf_root + Vector((0.095, 0.014, -0.028)), 0.014, 0.0035),
            (scarf_root + Vector((0.205, 0.004, -0.062)), 0.012, 0.0030),
            (scarf_root + Vector((0.305, -0.012, -0.090)), 0.009, 0.0024),
            (scarf_root + Vector((0.395, -0.004, -0.108)), 0.005, 0.0016),
            (scarf_root + Vector((0.440, -0.020, -0.116)), 0.0012, 0.0008),
        ], uvec((0, 1, 0)), n=8, subdiv=3),
        path_shell([
            (scarf_root + Vector((0.008, -0.014, 0.004)), 0.014, 0.0036),
            (scarf_root + Vector((0.090, -0.062, -0.028)), 0.013, 0.0034),
            (scarf_root + Vector((0.185, -0.145, -0.068)), 0.011, 0.0029),
            (scarf_root + Vector((0.275, -0.225, -0.100)), 0.008, 0.0023),
            (scarf_root + Vector((0.350, -0.290, -0.120)), 0.004, 0.0015),
            (scarf_root + Vector((0.385, -0.325, -0.128)), 0.0012, 0.0008),
        ], uvec((0, 1, 0)), n=8, subdiv=3),
    ], M['scarf'])
    add('ScarfTailFold', [path_shell([
        (scarf_root + Vector((0.020, -0.030, -0.014)), 0.008, 0.0024),
        (scarf_root + Vector((0.145, -0.115, -0.060)), 0.007, 0.0022),
        (scarf_root + Vector((0.265, -0.215, -0.100)), 0.004, 0.0016),
        (scarf_root + Vector((0.365, -0.308, -0.124)), 0.0008, 0.0008),
    ], uvec((0, 1, 0)), n=6, subdiv=3)], M['scarfShade'])

    # --- 7. Continuous tailored sleeves, gauntlet cuffs, fingerless gloves ---
    # One smooth 6-station loft per arm from buried shoulder root through the
    # elbow bend to the wrist: no cylindrical cap or hard elbow seam.
    sleeve_shells, elbow_seams = [], []
    for s, sh, el, ha in ((1, shoulder_r, elbow_r, hand_r),
                          (-1, shoulder_l, elbow_l, hand_l)):
        root = U((s * 0.118, 1.412, 0.002))
        mid_u = root.lerp(el, 0.48) + Vector((s * 0.014, 0.006, -0.010))
        mid_l = el.lerp(ha, 0.52) + Vector((s * 0.005, 0.000, -0.008))
        sleeve_shells.append(path_shell([
            (root, 0.066, 0.064),
            (sh + Vector((0, 0.004, 0)), 0.058, 0.056),
            (mid_u, 0.049, 0.049),
            (el, 0.042, 0.042),
            (mid_l, 0.037, 0.037),
            (ha + Vector((0, 0.012, 0)), 0.030, 0.030),
        # Z is the stable width axis for the near-horizontal shoulder segment;
        # using X there degenerates against the tangent and twists the ring.
        ], uvec((0, 0, 1)), n=12, subdiv=3, pleats=1, pleat_depth=0.07))
        # Fine elbow crease / tailored seam instead of a hard segment join
        elbow_seams.append(torus_shell(el + Vector((0, 0.014, 0)), 0.041, 0.041, 0.0028,
                                       n_ring=12, n_tube=5))
    add('Sleeves', sleeve_shells, M['coatSlate'])
    add('ElbowSeams', elbow_seams, M['coatDark'])
    add('GauntletCuffs', [
        torus_shell(elbow_r.lerp(hand_r, 0.80), 0.036, 0.036, 0.010,
                    n_ring=12, n_tube=6),
        torus_shell(elbow_l.lerp(hand_l, 0.80), 0.037, 0.037, 0.010,
                    n_ring=12, n_tube=6),
        path_shell([
            (elbow_r.lerp(hand_r, 0.78), 0.038, 0.038),
            (hand_r + Vector((0, 0.010, 0)), 0.034, 0.034),
        ], uvec((1, 0, 0)), n=10),
        path_shell([
            (elbow_l.lerp(hand_l, 0.78), 0.039, 0.039),
            (hand_l + Vector((0, 0.010, 0)), 0.035, 0.035),
        ], uvec((1, 0, 0)), n=10),
    ], M['coatDark'])
    # Gloves follow the forearm; the sword hand aligns its grip with the blade
    hand_r_dir = (hand_r - elbow_r).normalized()
    hand_l_dir = sword_dir
    add('Gloves', [
        path_shell([
            (hand_r - hand_r_dir * 0.035, 0.033, 0.033),
            (hand_r + hand_r_dir * 0.025, 0.030, 0.025),
            (hand_r + hand_r_dir * 0.065, 0.027, 0.019),
        ], uvec((1, 0, 0)), n=10),
        path_shell([
            (hand_l - hand_l_dir * 0.035, 0.034, 0.034),
            (hand_l + hand_l_dir * 0.025, 0.031, 0.026),
            (hand_l + hand_l_dir * 0.065, 0.028, 0.020),
        ], uvec((1, 0, 0)), n=10),
        box_shell(hand_r + hand_r_dir * 0.045, (0.027, 0.012, 0.010), 0.3, 2),
        box_shell(hand_l + hand_l_dir * 0.045, (0.027, 0.012, 0.010), 0.3, 2),
    ], M['leather'])
    add('GloveStraps', [
        torus_shell(hand_r - hand_r_dir * 0.020, 0.034, 0.034, 0.005, 10, 5),
        torus_shell(hand_l - hand_l_dir * 0.020, 0.035, 0.035, 0.005, 10, 5),
    ], M['strap'])
    add('Fingers', [
        ellipsoid_shell(hand_r + hand_r_dir * 0.078, (0.024, 0.014, 0.014), None, 8, 5),
        ellipsoid_shell(hand_l + hand_l_dir * 0.078, (0.024, 0.014, 0.014), None, 8, 5),
    ], M['skin'])

    # --- 8. Thin dark iron sword angled ~36 deg down-right (screen right) ---
    guard_c = hand_l + sword_dir * 0.068
    pommel_c = hand_l - sword_dir * 0.088
    tip_c = guard_c + sword_dir * 0.665
    add('SwordGrip', [path_shell([
        (pommel_c, 0.011, 0.011),
        (hand_l, 0.014, 0.014),
        (guard_c, 0.013, 0.013),
    ], sword_width, n=10)], M['leather'])
    add('SwordFittings', [
        ellipsoid_shell(pommel_c, (0.020, 0.020, 0.020), None, 10, 6),
        path_shell([(guard_c - sword_dir * 0.016, 0.017, 0.017),
                    (guard_c - sword_dir * 0.004, 0.019, 0.019)], sword_width, n=10),
    ], M['brass'])
    add('SwordCrossguard', [
        path_shell([
            (guard_c - sword_width * 0.098 - sword_dir * 0.024, 0.006, 0.011),
            (guard_c - sword_width * 0.055, 0.011, 0.014),
            (guard_c, 0.014, 0.017),
            (guard_c + sword_width * 0.055, 0.011, 0.014),
            (guard_c + sword_width * 0.098 - sword_dir * 0.024, 0.006, 0.011),
        ], sword_dir, n=8),
    ], M['brass'])
    add('SwordBlade', [path_shell([
        (guard_c, 0.021, 0.0050),
        (guard_c.lerp(tip_c, 0.25), 0.018, 0.0045),
        (guard_c.lerp(tip_c, 0.60), 0.012, 0.0032),
        (guard_c.lerp(tip_c, 0.88), 0.006, 0.0020),
        (tip_c, 0.0010, 0.0008),
    ], sword_width, n=6)], M['iron'])
    add('SwordEdge', [path_shell([
        (guard_c + sword_width * 0.017, 0.0020, 0.0016),
        (guard_c.lerp(tip_c, 0.45) + sword_width * 0.013, 0.0018, 0.0014),
        (guard_c.lerp(tip_c, 0.85) + sword_width * 0.005, 0.0012, 0.0010),
    ], sword_width, n=6)], M['steel'])

    # --- 9. Legs + thigh-high strapped boots --------------------------------
    leg_specs = [
        ('R', hip_r, knee_r, ankle_r),
        ('L', hip_l, knee_l, ankle_l),
    ]
    for side, hip, knee, ankle in leg_specs:
        add(f'Thigh.{side}', [path_shell([
            (hip + Vector((0, -0.010, 0)), 0.062, 0.058),
            (hip.lerp(knee, 0.5), 0.055, 0.051),
            (knee + Vector((0, 0.010, 0)), 0.047, 0.045),
        ], Vector((1, 0, 0)), n=10)], M['cloth'])
        boot_top = hip.lerp(knee, 0.22)
        add(f'BootUpper.{side}', [path_shell([
            (boot_top, 0.061, 0.058),
            (boot_top.lerp(knee, 0.45), 0.056, 0.053),
            (knee + Vector((0, 0.010, 0)), 0.050, 0.048),
        ], Vector((1, 0, 0)), n=12)], M['boot'])
        add(f'BootLower.{side}', [path_shell([
            (knee - Vector((0, 0.005, 0)), 0.049, 0.048),
            (knee.lerp(ankle, 0.45), 0.043, 0.042),
            (ankle, 0.036, 0.037),
        ], Vector((1, 0, 0)), n=12)], M['boot'])
        # Cuffs, front seam, angled straps and brass buckles
        cuff_shells = [
            torus_shell(boot_top + Vector((0, 0.004, 0)), 0.060, 0.057, 0.009, 14, 6),
            torus_shell(knee + Vector((0, 0.004, 0)), 0.049, 0.047, 0.009, 14, 6),
        ]
        add(f'BootCuffs.{side}', cuff_shells, M['coatDark'])
        front = Vector((0, 0, -1))
        add(f'BootStraps.{side}', [
            path_shell([
                (boot_top.lerp(knee, 0.30) + front * 0.055 + Vector((-0.052, 0.005, 0)), 0.007, 0.006),
                (boot_top.lerp(knee, 0.30) + front * 0.062, 0.008, 0.006),
                (boot_top.lerp(knee, 0.30) + front * 0.055 + Vector((0.052, -0.005, 0)), 0.007, 0.006),
            ], Vector((0, 1, 0)), n=6),
            path_shell([
                (knee.lerp(ankle, 0.30) + front * 0.045 + Vector((-0.042, 0, 0)), 0.006, 0.005),
                (knee.lerp(ankle, 0.30) + front * 0.050, 0.007, 0.005),
                (knee.lerp(ankle, 0.30) + front * 0.045 + Vector((0.042, 0, 0)), 0.006, 0.005),
            ], Vector((0, 1, 0)), n=6),
            path_shell([
                (boot_top + front * 0.055, 0.004, 0.003),
                (knee + front * 0.046, 0.004, 0.003),
                (ankle + front * 0.034, 0.003, 0.003),
            ], Vector((1, 0, 0)), n=6),
        ], M['strap'])
        add(f'BootBuckles.{side}',
            buckle_shells(boot_top.lerp(knee, 0.30) + front * 0.066, 0.024, 0.018, 0.008, 0.004)
            + buckle_shells(knee.lerp(ankle, 0.30) + front * 0.054, 0.022, 0.016, 0.008, 0.004),
            M['brass'])
        # Foot + flat heeled sole (bottom y = 0.028 before global shift)
        foot_x = ankle.x
        add(f'BootFoot.{side}', [path_shell([
            (Vector((foot_x, 0.086, ankle.z + 0.022)), 0.040, 0.043),
            (Vector((foot_x, 0.068, ankle.z - 0.055)), 0.041, 0.032),
            (Vector((foot_x, 0.056, ankle.z - 0.155)), 0.036, 0.022),
            (Vector((foot_x, 0.054, ankle.z - 0.195)), 0.022, 0.016),
        ], Vector((1, 0, 0)), n=10)], M['boot'])
        sole_z0 = ankle.z - 0.205
        sole_z1 = ankle.z + 0.070
        add(f'BootSole.{side}', [
            box_shell(Vector((foot_x, 0.038, (sole_z0 + sole_z1) * 0.5)),
                      (0.040, 0.010, (sole_z1 - sole_z0) * 0.5), 0.18, 3),
            box_shell(Vector((foot_x, 0.052, ankle.z + 0.042)),
                      (0.033, 0.024, 0.028), 0.18, 3),
        ], M['sole'])

    # --- 10. Normalise sole to y=0 and height to 1.732 m --------------------
    def all_points():
        for obj in parts:
            for v in obj.data.vertices:
                yield obj.matrix_world @ v.co

    # Deliberate deterministic micro-jitter on hair locks (subtle organic variation)
    hair_obj = next(o for o in parts if o.name == 'WindSweptHair')
    for v in hair_obj.data.vertices:
        v.co += Vector(((rng.random() - 0.5) * 0.0006,
                        (rng.random() - 0.5) * 0.0005,
                        (rng.random() - 0.5) * 0.0006))
    hair_obj.data.update()

    pts = list(all_points())
    min_y = min(p.y for p in pts)
    for obj in parts:
        for v in obj.data.vertices:
            v.co.y -= min_y
        obj.data.update()
    pts = list(all_points())
    height = max(p.y for p in pts)
    assert 1.65 <= height <= 1.85, f'unexpected pre-normalisation height {height:.4f}'
    scale = 1.732 / height
    for obj in parts:
        for v in obj.data.vertices:
            v.co *= scale
        obj.data.update()

    # Recompute final bounds / counts / materials
    pts = list(all_points())
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    tri_count = 0
    vertex_count = 0
    for obj in parts:
        obj.data.calc_loop_triangles()
        tri_count += len(obj.data.loop_triangles)
        vertex_count += len(obj.data.vertices)
    materials_used = []
    for obj in parts:
        for mat in obj.data.materials:
            if mat not in materials_used:
                materials_used.append(mat)

    # --- 11. Studio preview rig (Cycles CPU, no GPU assumptions) ------------
    world = bpy.data.worlds.new('Moonlit studio')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (0.068, 0.088, 0.120, 1.0)
    bg.inputs['Strength'].default_value = 1.0

    center = (bmin + bmax) * 0.5

    def aim(obj, target):
        """Point local -Z at target with local +Y aligned to world +Y (our up axis).

        mathutils.to_track_quat uses global +Z as the up reference, which rolls
        side/back cameras in a +Y-up scene; build the basis explicitly instead.
        """
        z_axis = (obj.location - Vector(target)).normalized()
        x_axis = Vector((0, 1, 0)).cross(z_axis).normalized()
        y_axis = z_axis.cross(x_axis).normalized()
        obj.rotation_euler = Matrix((x_axis, y_axis, z_axis)).transposed().to_euler()

    light_specs = [
        ('CoolKey', Vector((1.8, 2.4, -2.6)), (0.76, 0.85, 1.00), 420.0, 2.0),
        ('SlateFill', Vector((-2.2, 1.6, -2.2)), (0.62, 0.72, 0.88), 160.0, 2.6),
        ('WarmRim', Vector((-1.8, 2.0, 2.2)), (1.00, 0.62, 0.36), 300.0, 1.4),
        ('TopSoft', Vector((0.4, 3.1, -0.5)), (0.86, 0.90, 1.00), 110.0, 2.2),
    ]
    for name, pos, color, energy, size in light_specs:
        ld = bpy.data.lights.new(name, type='AREA')
        ld.color = color
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = center + pos
        lo.visible_camera = False  # area lights must not show in studio previews
        aim(lo, center)

    cam_data = bpy.data.cameras.new('StudioCam')
    cam_data.type = 'ORTHO'
    cam = bpy.data.objects.new('StudioCam', cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16 if quality == 'preview' else 28
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.render.resolution_x = 720
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'

    res_x, res_y = scene.render.resolution_x, scene.render.resolution_y
    aspect = res_x / res_y
    # Direction offsets: front = -Z (figure faces -Z). World +X is screen LEFT.
    views = {
        'front': Vector((0.0, 0.06, -3.6)),
        'three_quarter': Vector((1.75, 0.45, -3.15)),
        'side': Vector((3.6, 0.06, -0.10)),
        'back': Vector((0.0, 0.06, 3.6)),
    }
    view_files = {}
    for vname, offset in views.items():
        cam.location = center + offset
        aim(cam, center)
        bpy.context.view_layer.update()
        inv = cam.matrix_world.inverted()
        cpts = [inv @ p for p in pts]
        lo_x, hi_x = min(p.x for p in cpts), max(p.x for p in cpts)
        lo_y, hi_y = min(p.y for p in cpts), max(p.y for p in cpts)
        w, h = hi_x - lo_x, hi_y - lo_y
        # view_frame gives the exact camera-local render window for this aspect;
        # scale ortho_scale so the figure fills ~88% of the tighter dimension.
        frame = cam_data.view_frame(scene=scene)
        fw = max(p.x for p in frame) - min(p.x for p in frame)
        fh = max(p.y for p in frame) - min(p.y for p in frame)
        cam_data.ortho_scale *= max((w * 1.14) / fw, (h * 1.14) / fh)
        cam.location += cam.rotation_euler.to_matrix() @ Vector(((lo_x + hi_x) * 0.5, (lo_y + hi_y) * 0.5, 0.0))
        print(f'view {vname}: ortho_scale={cam_data.ortho_scale:.3f} w={w:.3f} h={h:.3f}', flush=True)
        fp = out / f'heroine_{vname}.png'
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        view_files[vname] = fp.name

    # --- 12. Exports (glTF with coordinates preserved: export_yup=False) ----
    glb_path = out / 'heroine.glb'
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format='GLB',
        use_selection=False,
        export_apply=True,
        export_yup=False,          # Blender scene is already +Y up, front -Z
        export_materials='EXPORT',
        export_normals=True,
        export_texcoords=False,
        export_lights=False,
        export_cameras=False,
        export_extras=True,
    )
    blend_path = out / 'heroine.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)

    manifest = {
        'asset': 'heroine',
        'generator': 'hmphdev/after-ash-studio art/heroine.py',
        'blender_version': bpy.app.version_string,
        'seed': SEED,
        'quality': quality,
        'bounds': {
            'min': [round(bmin.x, 5), round(bmin.y, 5), round(bmin.z, 5)],
            'max': [round(bmax.x, 5), round(bmax.y, 5), round(bmax.z, 5)],
            'height_m': round(bmax.y - bmin.y, 5),
            'sole_y': round(bmin.y, 5),
        },
        'part_count': len(parts),
        'parts': [o.name for o in parts],
        'tri_count': tri_count,
        'vertex_count': vertex_count,
        'materials': [
            {
                'name': m.name,
                'base_color_linear': [round(c, 5) for c in m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value[:3]],
                'roughness': round(m.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value, 3),
                'metallic': round(m.node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value, 3),
            }
            for m in materials_used
        ],
        'conventions': {
            'handedness': 'right-handed',
            'units': 'metres',
            'winding': 'GL_CCW',
            'up': '+Y',
            'front': '-Z',
            'sole_y': 0.0,
            'height_range_m': [1.70, 1.74],
            'pose': 'contrapposto: weight on +X leg, upper-body Ry(0.12) * Rz(0.045) about waist y=0.98',
            'screen_left': '+X (scarf tails and hair stream +X)',
            'screen_right': '-X (sword held in -X hand, ~36 deg down-right)',
            'gltf_export_yup': False,
        },
        'files': {
            'glb': glb_path.name,
            'blend': blend_path.name,
            'manifest': 'heroine_manifest.json',
            'views': view_files,
        },
    }
    (out / 'heroine_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'HEROINE OK: {len(parts)} parts, {tri_count} tris, {len(materials_used)} materials, '
          f'height {bmax.y - bmin.y:.4f} m, sole {bmin.y:.5f}')
    return manifest
