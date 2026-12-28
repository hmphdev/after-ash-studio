"""After Ash — procedural heroine asset studio (likeness pass).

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
  out/heroine.blend            editable Blender 4.3 scene
  out/heroine_manifest.json    bounds, part/tri counts, materials, conventions
  out/heroine_{front,three_quarter,side,back}.png   Cycles CPU studio previews
"""
from __future__ import annotations

import json
import random
from math import cos, pi, sin
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

SEED = 20261228

# ----------------------------------------------------------------------------
# Posed contrapposto frame (+Y up, front -Z, waist pivot y = 0.98)
# ----------------------------------------------------------------------------
WAIST = Vector((0.0, 0.98, 0.0))
HEAD_PIVOT = Vector((0.0, 1.50, 0.0))
R_UP3 = (Matrix.Rotation(0.16, 3, 'Y') @ Matrix.Rotation(0.075, 3, 'Z')).to_3x3()
R_HEAD3 = (R_UP3 @ Matrix.Rotation(-0.09, 3, 'Y')
           @ Matrix.Rotation(-0.06, 3, 'Z')
           @ Matrix.Rotation(0.04, 3, 'X'))


def U(p):
    """Upper-body contrapposto transform (waist pivot; hips counter-shift)."""
    return WAIST + R_UP3 @ (Vector(p) - WAIST)


def Uv(p):
    return (R_UP3 @ Vector(p)).normalized()


def H(p):
    """Head-local coordinates (origin at head pivot, tilted/turned slightly)."""
    return U(HEAD_PIVOT) + R_HEAD3 @ Vector(p)


def Hv(p):
    return (R_HEAD3 @ Vector(p)).normalized()


# ----------------------------------------------------------------------------
# Closed lofted-shell builders (no bmesh: pip bpy wheel omits the bmesh module)
# ----------------------------------------------------------------------------
def ellipse_ring(center, u, v, ru, rv, n=10):
    return [
        center + u * (ru * cos(2 * pi * k / n)) + v * (rv * sin(2 * pi * k / n))
        for k in range(n)
    ]


def _cr(p0, p1, p2, p3, t):
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)


def smooth_stations(stations, subdiv=3):
    """Catmull-Rom resample of (center, half_width, half_thickness)."""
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


def path_shell(stations, width_axis, n=10, subdiv=3, pleats=0, pleat_depth=0.0):
    """Smooth tapered elliptical loft along a curved spine with optional pleats."""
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


def vertical_shell(sections, n=14, transform=None, folds=0.0):
    """Loft horizontal elliptical rings: (x, y, z, rx, rz, yaw)."""
    rings = []
    for x, y, z, rx, rz, yaw in sections:
        c = Vector((x, y, z))
        u = Vector((cos(yaw), 0, sin(yaw)))
        v = Vector((sin(yaw), 0, -cos(yaw)))  # u x v = +Y, matching ascending rings
        ring = ellipse_ring(c, u, v, max(rx, 0.0006), max(rz, 0.0006), n)
        if folds:
            for k in range(n):
                fac = 1.0 + folds * sin(3 * (2 * pi * k / n) + 2.1 * y)
                ring[k] = c + (ring[k] - c) * fac
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def torus_shell(center, rx, rz, tube, n_ring=18, n_tube=6, transform=None, tilt=(0, 0, 0)):
    tilt_m = (Matrix.Rotation(tilt[0], 3, 'X') @ Matrix.Rotation(tilt[1], 3, 'Y')
              @ Matrix.Rotation(tilt[2], 3, 'Z'))
    rings = []
    for i in range(n_ring):
        a = 2 * pi * i / n_ring
        c = Vector(center) + tilt_m @ Vector((rx * cos(a), 0, rz * sin(a)))
        radial = (tilt_m @ Vector((cos(a), 0, sin(a)))).normalized()
        up = (tilt_m @ Vector((0, 1, 0))).normalized()
        ring = ellipse_ring(c, radial, up, tube, tube, n_tube)
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, True)


def cloth_band_shell(center, rx, rz, half_radial, half_height,
                     n_ring=22, n_tube=8, transform=None, tilt=(0, 0, 0),
                     wave=0.005, phase=0.0):
    """Flattened, softly creased cloth collar loop (not a round torus)."""
    tilt_m = (Matrix.Rotation(tilt[0], 3, 'X') @ Matrix.Rotation(tilt[1], 3, 'Y')
              @ Matrix.Rotation(tilt[2], 3, 'Z'))
    rings = []
    for i in range(n_ring):
        a = 2 * pi * i / n_ring
        c = Vector(center) + tilt_m @ Vector((rx * cos(a), wave * sin(2 * a + phase), rz * sin(a)))
        radial = (tilt_m @ Vector((cos(a), 0, sin(a)))).normalized()
        up = (tilt_m @ Vector((0, 1, 0))).normalized()
        # radial x up = loop tangent -> outward winding
        rings.append(ellipse_ring(c, radial, up, half_radial, half_height, n_tube))
    if transform is not None:
        rings = [[transform(p) for p in ring] for ring in rings]
    return (rings, True)


def ellipsoid_shell(center, radii, transform=None, n=10, rows=6):
    c0 = Vector(center)
    rx, ry, rz = radii
    rings = []
    for j in range(rows + 1):
        t = -pi / 2 + 0.08 + (pi - 0.16) * j / rows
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
    """Soft chamfered leather pouch / buckle bar loft along Y."""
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
    """One closed manifold mesh object from lofted shells (analytic outward winding)."""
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


def buckle_shells(center, w, h, d, bar, transform=None):
    c0 = Vector(center)
    shells = []
    for off in ((0, (h - bar) * 0.5, 0), (0, -(h - bar) * 0.5, 0)):
        shells.append(box_shell(c0 + Vector(off), (w * 0.5, d * 0.5, bar * 0.5), 0.3, 2, transform))
    for off in ((-(w - bar) * 0.5, 0, 0), ((w - bar) * 0.5, 0, 0)):
        shells.append(box_shell(c0 + Vector(off), (bar * 0.5, d * 0.5, h * 0.5), 0.3, 2, transform))
    shells.append(box_shell(c0 + Vector((0, 0, -d * 0.2)), (w * 0.26, d * 0.3, bar * 0.35), 0.3, 2, transform))
    return shells


# ----------------------------------------------------------------------------
# Matte PBR materials with subtle procedural weave/grain (studio preview only;
# glTF exports clean baseColor/roughness/metallic)
# ----------------------------------------------------------------------------
def srgb_hex(hexcode):
    def conv(v):
        c = v / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(conv(int(hexcode[i:i + 2], 16)) for i in (0, 2, 4))


def make_material(name, hexcode, roughness=0.90, metallic=0.0, grain=0.0, scale=210.0):
    rgb = srgb_hex(hexcode)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*rgb, 1.0)
    nt = m.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0)
    bs.inputs['Roughness'].default_value = roughness
    bs.inputs['Metallic'].default_value = metallic
    if 'Specular IOR Level' in bs.inputs:
        bs.inputs['Specular IOR Level'].default_value = 0.22 if metallic < 0.5 else 0.5
    if grain > 0:
        tc = nt.nodes.new('ShaderNodeTexCoord')
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = scale
        noise.inputs['Detail'].default_value = 4.0
        noise.inputs['Roughness'].default_value = 0.72
        nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = grain
        bump.inputs['Distance'].default_value = 0.0014
        nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], bs.inputs['Normal'])
    return m


def palette():
    return {
        'coat': make_material('CoatCharcoal', '22252a', 0.91, 0.02, 0.18, 240),
        'coatSlate': make_material('CoatSlate', '2f333a', 0.89, 0.03, 0.16, 230),
        'coatDark': make_material('CoatNearBlack', '181b20', 0.93, 0.01, 0.16, 210),
        'cloth': make_material('Undersuit', '1b1e23', 0.94, 0.0, 0.20, 260),
        'leather': make_material('LeatherDark', '2b241f', 0.78, 0.02, 0.22, 160),
        'strap': make_material('LeatherStrap', '463529', 0.76, 0.02, 0.20, 170),
        'boot': make_material('BootLeather', '282220', 0.74, 0.03, 0.20, 150),
        'sole': make_material('BootSole', '141517', 0.92, 0.0, 0.10, 120),
        'scarf': make_material('ScarfCrimson', '9e2027', 0.94, 0.0, 0.24, 300),
        'scarfShade': make_material('ScarfFold', '7e1920', 0.95, 0.0, 0.24, 300),
        'hair': make_material('HairDark', '14151a', 0.62, 0.04, 0.08, 260),
        'skin': make_material('SkinPale', 'd9bcab', 0.84, 0.0, 0.04, 320),
        'skinShade': make_material('SkinShade', 'b99282', 0.88, 0.0, 0.04, 320),
        'eyeWhite': make_material('EyeSclera', 'e8e3dc', 0.52, 0.0),
        'eyeIris': make_material('EyeIris', '14171d', 0.40, 0.0),
        'lip': make_material('LipRose', '8d4b50', 0.72, 0.0),
        'iron': make_material('IronDark', '22262c', 0.48, 0.84, 0.06, 140),
        'steel': make_material('SteelEdge', '6f7882', 0.36, 0.88),
        'brass': make_material('BrassTrim', '997746', 0.46, 0.82, 0.05, 140),
    }


# ----------------------------------------------------------------------------
# Heroine build
# ----------------------------------------------------------------------------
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

    # --- Posed skeleton (clear contrapposto S-curve) ------------------------
    # Weight on +X leg (screen left); -X leg stepped forward with bent knee.
    hip_r = Vector((0.096, 0.880, 0.010))
    knee_r = Vector((0.104, 0.462, 0.018))
    ankle_r = Vector((0.112, 0.078, 0.022))
    hip_l = Vector((-0.068, 0.880, -0.006))
    knee_l = Vector((-0.098, 0.462, -0.092))
    ankle_l = Vector((-0.116, 0.082, -0.152))

    shoulder_r = U((0.176, 1.395, 0.000))     # +X / screen-left free arm
    shoulder_l = U((-0.176, 1.395, 0.000))    # -X / screen-right sword arm
    elbow_r = U((0.206, 1.145, -0.052))
    elbow_l = U((-0.206, 1.148, -0.028))
    hand_r = elbow_r + Vector((-0.018, -0.228, -0.108))   # slightly bent forward
    hand_l = elbow_l + Vector((-0.056, -0.242, -0.138))
    sword_dir = Vector((-0.55, -0.80, -0.24)).normalized()  # ~35 deg down-right
    sword_width = (Vector((1, 0, 0)) - sword_dir * sword_dir.x).normalized()

    wx = Uv((1, 0, 0))
    wz = Uv((0, 0, 1))
    wy = Uv((0, 1, 0))

    # --- 1. Tailored hourglass coat bodice + shoulder yoke -------------------
    add('CoatBody', [vertical_shell([
        (0.000, 0.890, 0.008, 0.126, 0.092, 0.0),
        (0.000, 0.940, 0.004, 0.124, 0.090, 0.0),
        (0.000, 0.998, -0.002, 0.098, 0.080, 0.0),   # cinched waist
        (0.000, 1.060, -0.006, 0.107, 0.086, 0.0),
        (0.000, 1.145, -0.010, 0.126, 0.096, 0.0),
        (0.000, 1.235, -0.010, 0.141, 0.103, 0.0),
        (0.000, 1.315, -0.006, 0.150, 0.104, 0.0),   # chest
        (0.000, 1.375, 0.000, 0.156, 0.098, 0.0),   # sloped shoulder shelf
        (0.000, 1.410, 0.004, 0.132, 0.090, 0.0),
        (0.000, 1.432, 0.008, 0.080, 0.070, 0.0),
    ], n=18, transform=U, folds=0.024)], M['coatSlate'])
    # Soft sloped shoulder yoke blending coat into sleeve roots
    yoke = []
    for s in (-1, 1):
        yoke.append(path_shell([
            (U((s * 0.045, 1.442, 0.008)), 0.030, 0.014),
            (U((s * 0.105, 1.436, -0.006)), 0.036, 0.014),
            (U((s * 0.160, 1.416, -0.010)), 0.032, 0.012),
            (U((s * 0.198, 1.388, 0.000)), 0.016, 0.009),
        ], wz, n=10, subdiv=3, pleats=1, pleat_depth=0.12))
    add('ShoulderYoke', yoke, M['coat'])

    # Contoured near-black front vest + princess seams + central zipper
    add('FrontVest', [path_shell([
        (U((0.000, 1.412, -0.084)), 0.062, 0.010),
        (U((0.000, 1.320, -0.100)), 0.066, 0.010),
        (U((0.000, 1.220, -0.106)), 0.058, 0.010),
        (U((0.000, 1.100, -0.094)), 0.044, 0.009),
        (U((0.000, 1.000, -0.084)), 0.040, 0.009),
        (U((0.000, 0.910, -0.084)), 0.056, 0.008),
    ], wx, n=10, subdiv=3, pleats=1, pleat_depth=0.12)], M['coatDark'])
    seam_shells = [path_shell([
        (U((0.000, 1.365, -0.098)), 0.0022, 0.0020),
        (U((0.000, 1.180, -0.112)), 0.0020, 0.0018),
        (U((0.000, 0.960, -0.096)), 0.0018, 0.0018),
    ], wx, n=6, subdiv=3)]
    for s in (-1, 1):
        seam_shells.append(path_shell([
            (U((s * 0.048, 1.315, -0.102)), 0.0016, 0.0014),
            (U((s * 0.032, 1.155, -0.103)), 0.0015, 0.0014),
            (U((s * 0.030, 1.010, -0.090)), 0.0014, 0.0014),
        ], wx, n=6, subdiv=3))
    add('TailoringSeams', seam_shells, M['strap'])

    # Broad notched lapels: wide at collar/shoulder, tapering to waist V
    lapels, piping = [], []
    for s in (-1, 1):
        st = [
            (U((s * 0.086, 1.436, -0.062)), 0.020, 0.011),
            (U((s * 0.126, 1.400, -0.076)), 0.038, 0.010),
            (U((s * 0.100, 1.330, -0.104)), 0.032, 0.009),
            (U((s * 0.058, 1.235, -0.114)), 0.020, 0.007),
            (U((s * 0.012, 1.140, -0.110)), 0.004, 0.004),
        ]
        lapels.append(path_shell(st, wx, n=10, subdiv=3))
        piping.append(path_shell([(p - Uv((0, 0, 1)) * 0.006, 0.0014, 0.0014)
                                  for p, _, _ in st], wx, n=6, subdiv=3))
    add('Lapels', lapels, M['coat'])
    add('LapelPiping', piping, M['strap'])
    add('Collar', [cloth_band_shell(U((0.000, 1.442, -0.004)), 0.072, 0.066,
                                    0.012, 0.022, 18, 8, U, (0.14, 0, 0))], M['coatDark'])

    # Diagonal leather bandolier across chest (signature p3 detail)
    add('Bandolier', [path_shell([
        (U((-0.155, 1.400, -0.055)), 0.015, 0.006),
        (U((-0.095, 1.310, -0.100)), 0.016, 0.006),
        (U((-0.010, 1.205, -0.122)), 0.016, 0.006),
        (U((0.065, 1.100, -0.108)), 0.015, 0.006),
        (U((0.118, 1.005, -0.070)), 0.014, 0.006),
    ], Uv((0.6, 0.8, 0.0)), n=8, subdiv=3)], M['strap'])
    add('BandolierFittings',
        buckle_shells(U((-0.055, 1.265, -0.116)), 0.028, 0.022, 0.009, 0.004, U)
        + [ellipsoid_shell(U((-0.095, 1.310, -0.106)), (0.005, 0.005, 0.004), U, 6, 4),
           ellipsoid_shell(U((0.065, 1.100, -0.114)), (0.005, 0.005, 0.004), U, 6, 4)],
        M['brass'])

    # --- 2. Double belt, brass buckles, pouches, field pack ------------------
    add('Waistband', [torus_shell(U((0.000, 0.998, 0.000)), 0.106, 0.086, 0.012,
                                  18, 6, U)], M['coatDark'])
    add('DoubleBelt', [
        torus_shell(U((0.000, 1.024, 0.000)), 0.112, 0.090, 0.008, 18, 6, U),
        torus_shell(U((0.000, 0.982, 0.000)), 0.110, 0.088, 0.008, 18, 6, U),
        box_shell(U((0.058, 0.940, -0.092)), (0.007, 0.034, 0.005), 0.3, 3, U),
    ], M['strap'])
    add('BeltBuckles',
        buckle_shells(U((0.000, 1.024, -0.098)), 0.040, 0.026, 0.010, 0.005, U)
        + buckle_shells(U((0.000, 0.982, -0.096)), 0.040, 0.026, 0.010, 0.005, U),
        M['brass'])
    pouches, rivets = [], []
    for px, py, pz, sx, sy, sz in [
        (-0.128, 0.988, -0.012, 0.028, 0.040, 0.022),
        (0.128, 0.988, -0.012, 0.028, 0.040, 0.022),
        (-0.090, 0.958, -0.080, 0.020, 0.030, 0.017),
    ]:
        pouches.append(box_shell(U((px, py, pz)), (sx, sy, sz), 0.22, 3, U))
        pouches.append(box_shell(U((px, py + sy * 0.65, pz - sz * 0.25)),
                                 (sx * 0.98, 0.007, sz * 1.05), 0.22, 2, U))
        rivets.append(ellipsoid_shell(U((px, py + sy * 0.65, pz - sz * 1.30)),
                                      (0.004, 0.004, 0.003), U, 6, 4))
    add('HipPouches', pouches, M['leather'])
    add('PouchRivets', rivets, M['brass'])
    add('BackPack', [
        path_shell([(U((-0.085, 1.230, 0.115)), 0.040, 0.040),
                    (U((0.000, 1.230, 0.122)), 0.044, 0.044),
                    (U((0.085, 1.230, 0.115)), 0.040, 0.040)], wz, n=10),
        ellipsoid_shell((0.000, 1.060, 0.132), (0.085, 0.110, 0.042), U, 10, 6),
    ], M['leather'])

    # --- 3. Flared split coat skirt + curved wind-raked drapes ---------------
    # Peplum/front skirt flares from the cinched waist; curved pleated panels
    # with staggered pointed hems instead of flat rigid triangles.
    add('CoatSkirt', [
        path_shell([
            (U((-0.068, 1.005, -0.050)), 0.032, 0.012),
            (U((-0.092, 0.900, -0.062)), 0.044, 0.011),
            (U((-0.118, 0.780, -0.074)), 0.056, 0.009),
            (U((-0.142, 0.660, -0.082)), 0.062, 0.007),
            (U((-0.128, 0.565, -0.076)), 0.046, 0.005),
            (U((-0.112, 0.510, -0.064)), 0.014, 0.003),
        ], wx, n=12, subdiv=3, pleats=2, pleat_depth=0.30),
        path_shell([
            (U((0.068, 1.005, -0.050)), 0.032, 0.012),
            (U((0.096, 0.895, -0.064)), 0.044, 0.011),
            (U((0.126, 0.770, -0.078)), 0.056, 0.009),
            (U((0.152, 0.650, -0.086)), 0.060, 0.007),
            (U((0.168, 0.555, -0.078)), 0.042, 0.005),
            (U((0.178, 0.490, -0.066)), 0.012, 0.003),
        ], wx, n=12, subdiv=3, pleats=2, pleat_depth=0.30),
        path_shell([
            (U((-0.015, 1.005, 0.075)), 0.062, 0.013),
            (U((0.010, 0.870, 0.100)), 0.076, 0.011),
            (U((0.045, 0.710, 0.130)), 0.092, 0.009),
            (U((0.088, 0.550, 0.160)), 0.100, 0.007),
            (U((0.135, 0.430, 0.185)), 0.072, 0.005),
            (U((0.165, 0.370, 0.200)), 0.020, 0.003),
        ], wx, n=12, subdiv=3, pleats=3, pleat_depth=0.32),
    ], M['coatDark'])
    # Wind-raked cloak drapes with curved spines and 3 longitudinal fold ridges
    add('CloakDrapes', [
        path_shell([
            (U((-0.090, 1.395, 0.100)), 0.024, 0.009),
            (U((-0.070, 1.210, 0.138)), 0.032, 0.008),
            (U((-0.028, 1.010, 0.180)), 0.040, 0.007),
            (U((0.020, 0.810, 0.222)), 0.046, 0.006),
            (U((0.065, 0.630, 0.255)), 0.034, 0.004),
            (U((0.090, 0.515, 0.275)), 0.010, 0.003),
        ], wx, n=12, subdiv=3, pleats=3, pleat_depth=0.32),
        path_shell([
            (U((0.005, 1.395, 0.110)), 0.026, 0.009),
            (U((0.040, 1.200, 0.158)), 0.036, 0.008),
            (U((0.090, 0.995, 0.208)), 0.044, 0.007),
            (U((0.150, 0.790, 0.255)), 0.048, 0.006),
            (U((0.200, 0.600, 0.288)), 0.036, 0.004),
            (U((0.230, 0.480, 0.305)), 0.012, 0.003),
        ], wx, n=12, subdiv=3, pleats=3, pleat_depth=0.32),
        path_shell([
            (U((0.085, 1.390, 0.108)), 0.022, 0.009),
            (U((0.125, 1.195, 0.155)), 0.030, 0.008),
            (U((0.175, 0.995, 0.202)), 0.038, 0.007),
            (U((0.228, 0.810, 0.245)), 0.040, 0.006),
            (U((0.278, 0.650, 0.272)), 0.026, 0.004),
            (U((0.305, 0.550, 0.282)), 0.009, 0.003),
        ], wx, n=12, subdiv=3, pleats=3, pleat_depth=0.32),
    ], M['coatSlate'])

    # --- 4. Sculpted V-oval head, almond eyes, brows, lips -------------------
    add('HeadFace', [vertical_shell([
        (0.000, -0.034, -0.030, 0.012, 0.016, 0),   # pointed chin
        (0.000, -0.014, -0.026, 0.030, 0.036, 0),
        (0.000, 0.018, -0.018, 0.052, 0.058, 0),   # V jaw
        (0.000, 0.055, -0.010, 0.070, 0.078, 0),   # cheekbones
        (0.000, 0.095, -0.004, 0.082, 0.090, 0),   # eye level
        (0.000, 0.140, 0.002, 0.086, 0.095, 0),   # brows
        (0.000, 0.182, 0.008, 0.080, 0.088, 0),
        (0.000, 0.214, 0.012, 0.048, 0.054, 0),
        (0.000, 0.226, 0.012, 0.010, 0.012, 0),
    ], n=18, transform=H),
        ellipsoid_shell((-0.086, 0.078, 0.006), (0.010, 0.024, 0.015), H, 8, 5),
        ellipsoid_shell((0.086, 0.078, 0.006), (0.010, 0.024, 0.015), H, 8, 5),
        # Narrow sculpted nose bridge + small tip and alae
        path_shell([
            (H((0.000, 0.122, -0.090)), 0.0038, 0.0045),
            (H((0.000, 0.100, -0.098)), 0.0042, 0.0055),
            (H((0.000, 0.080, -0.106)), 0.0052, 0.0070),
            (H((0.000, 0.069, -0.107)), 0.0070, 0.0072),
        ], Hv((1, 0, 0)), n=8, subdiv=3),
        ellipsoid_shell((0.000, 0.068, -0.106), (0.0070, 0.0045, 0.0060), H, 8, 5),
        ellipsoid_shell((-0.006, 0.067, -0.103), (0.0032, 0.0025, 0.0028), H, 6, 4),
        ellipsoid_shell((0.006, 0.067, -0.103), (0.0032, 0.0025, 0.0028), H, 6, 4),
    ], M['skin'])
    add('Neck', [vertical_shell([
        (0.000, 1.395, 0.000, 0.040, 0.039, 0),
        (0.000, 1.455, -0.002, 0.036, 0.035, 0),
        (0.000, 1.505, -0.003, 0.039, 0.038, 0),
    ], n=10, transform=U)], M['skin'])

    eye_white, eye_dark, catch = [], [], []
    for s in (-1, 1):
        # Almond sclera + dark iris + catchlight (seated proud of V-oval face)
        eye_white.append(ellipsoid_shell(
            (s * 0.031, 0.112, -0.089), (0.0150, 0.0090, 0.0050), H, 10, 6))
        eye_dark.append(ellipsoid_shell(
            (s * 0.0315, 0.111, -0.0935), (0.0074, 0.0084, 0.0025), H, 10, 6))
        catch.append(ellipsoid_shell(
            (s * 0.0292, 0.1145, -0.0958), (0.0021, 0.0021, 0.0012), H, 6, 4))
        # Winged upper lash line, fine lower lash, arched thin brow
        eye_dark.append(path_shell([
            (H((s * 0.014, 0.121, -0.094)), 0.0012, 0.0018),
            (H((s * 0.031, 0.123, -0.096)), 0.0018, 0.0022),
            (H((s * 0.045, 0.1245, -0.091)), 0.0013, 0.0018),
            (H((s * 0.052, 0.1265, -0.083)), 0.0005, 0.0009),
        ], Hv((0, 1, 0)), n=6, subdiv=3))
        eye_dark.append(path_shell([
            (H((s * 0.017, 0.103, -0.092)), 0.0006, 0.0012),
            (H((s * 0.031, 0.1025, -0.094)), 0.0009, 0.0014),
            (H((s * 0.044, 0.1035, -0.089)), 0.0006, 0.0010),
        ], Hv((0, 1, 0)), n=6, subdiv=3))
        eye_dark.append(path_shell([
            (H((s * 0.013, 0.137, -0.086)), 0.0010, 0.0016),
            (H((s * 0.028, 0.141, -0.084)), 0.0018, 0.0020),
            (H((s * 0.043, 0.1415, -0.079)), 0.0016, 0.0018),
            (H((s * 0.054, 0.1385, -0.072)), 0.0009, 0.0012),
        ], Hv((0, 1, 0)), n=6, subdiv=3))
        eye_dark.append(ellipsoid_shell(
            (s * 0.0055, 0.064, -0.101), (0.0020, 0.0012, 0.0012), H, 6, 4))
    add('EyeSclera', eye_white, M['eyeWhite'])
    add('EyesIrisBrows', eye_dark, M['eyeIris'])
    add('EyeCatchlights', catch, M['eyeWhite'])
    add('Lips', [
        path_shell([
            (H((-0.015, 0.045, -0.084)), 0.0010, 0.0014),
            (H((-0.005, 0.043, -0.088)), 0.0020, 0.0019),
            (H((0.005, 0.043, -0.088)), 0.0020, 0.0019),
            (H((0.015, 0.045, -0.084)), 0.0010, 0.0014),
        ], Hv((0, 1, 0)), n=6, subdiv=3),
        ellipsoid_shell((0.000, 0.037, -0.085), (0.009, 0.0028, 0.0025), H, 8, 4),
    ], M['lip'])
    # Subtle flush facial shading (nose sides, under-lower-lip, jawline)
    shade = [
        ellipsoid_shell((-0.005, 0.090, -0.097), (0.0016, 0.009, 0.0014), H, 6, 4),
        ellipsoid_shell((0.005, 0.090, -0.097), (0.0016, 0.009, 0.0014), H, 6, 4),
    ]
    for s in (-1, 1):
        shade.append(path_shell([
            (H((s * 0.018, 0.128, -0.090)), 0.0008, 0.0011),
            (H((s * 0.033, 0.130, -0.092)), 0.0010, 0.0012),
            (H((s * 0.045, 0.131, -0.087)), 0.0006, 0.0009),
        ], Hv((0, 1, 0)), n=6, subdiv=3))
    add('FaceShading', shade, M['skinShade'])

    # --- 5. Layered curved hair (side part, bangs, windswept locks, braid) ---
    hair = [
        # Full dark cap covering crown, back and sides
        ellipsoid_shell((0.000, 0.110, 0.022), (0.105, 0.116, 0.108), H, 16, 8),
        ellipsoid_shell((-0.015, 0.196, -0.020), (0.092, 0.034, 0.072), H, 12, 6),
        ellipsoid_shell((0.000, 0.065, 0.060), (0.100, 0.100, 0.072), H, 12, 7),
    ]
    hw = Hv((0, 1, 0))
    hx = Hv((1, 0, 0))
    # 6 diagonal bangs with side part: sweep across forehead, central y >= .136,
    # outer tapered tips frame temples (|x| > .065) without covering the eyes.
    bangs = [
        [(-0.062, 0.205, -0.050, .011, .008), (-0.022, 0.190, -0.086, .013, .007),
         (0.016, 0.173, -0.092, .009, .006), (0.048, 0.158, -0.086, .005, .004),
         (0.068, 0.145, -0.076, .0012, .002)],
        [(-0.072, 0.200, -0.044, .012, .008), (-0.025, 0.188, -0.088, .014, .007),
         (0.024, 0.168, -0.095, .010, .006), (0.066, 0.146, -0.084, .005, .004),
         (0.090, 0.115, -0.068, .0012, .002)],
        [(-0.082, 0.192, -0.038, .013, .009), (-0.030, 0.180, -0.084, .014, .008),
         (0.030, 0.161, -0.094, .010, .007), (0.082, 0.132, -0.080, .006, .005),
         (0.108, 0.098, -0.058, .003, .003), (0.122, 0.070, -0.042, .0012, .002)],
        [(-0.048, 0.210, -0.036, .012, .008), (0.002, 0.200, -0.082, .013, .007),
         (0.052, 0.178, -0.090, .009, .006), (0.092, 0.152, -0.074, .004, .004),
         (0.116, 0.130, -0.060, .0012, .002)],
        [(0.012, 0.206, -0.064, .010, .007), (-0.032, 0.196, -0.090, .011, .006),
         (-0.068, 0.178, -0.082, .007, .005), (-0.090, 0.155, -0.066, .0012, .002)],
        [(-0.070, 0.212, -0.005, .014, .009), (0.010, 0.208, -0.028, .015, .008),
         (0.080, 0.192, -0.038, .011, .007), (0.140, 0.164, -0.030, .005, .004),
         (0.178, 0.136, -0.018, .0012, .002)],
    ]
    for spec in bangs:
        hair.append(path_shell([(H((x, y, z)), w, t) for x, y, z, w, t in spec],
                               hw, n=8, subdiv=3))
    # Wind-swept curved locks: varied thickness/length, arcing downward as they
    # stream toward +X (screen left), with drooping curled tips (no flat spikes).
    wind = [
        [(-0.080, 0.195, -0.028, .019, .011), (-0.010, 0.202, -0.052, .021, .010),
         (0.065, 0.186, -0.044, .015, .008), (0.125, 0.152, -0.026, .008, .005),
         (0.162, 0.112, -0.012, .0014, .002)],
        [(-0.060, 0.184, -0.060, .013, .010), (0.010, 0.190, -0.078, .015, .009),
         (0.072, 0.172, -0.064, .011, .007), (0.122, 0.138, -0.042, .005, .004),
         (0.145, 0.100, -0.026, .0012, .002)],
        [(-0.092, 0.170, -0.036, .017, .011), (-0.020, 0.180, -0.068, .016, .010),
         (0.046, 0.168, -0.064, .011, .008), (0.098, 0.136, -0.044, .005, .004),
         (0.120, 0.098, -0.028, .0012, .002)],
        [(0.070, 0.180, -0.030, .018, .011), (0.130, 0.172, -0.012, .016, .010),
         (0.188, 0.140, 0.010, .011, .007), (0.222, 0.098, 0.026, .005, .004),
         (0.235, 0.056, 0.032, .0012, .002)],
        [(-0.020, 0.200, 0.045, .018, .012), (0.055, 0.198, 0.052, .018, .010),
         (0.122, 0.178, 0.070, .012, .008), (0.168, 0.140, 0.084, .006, .004),
         (0.186, 0.102, 0.090, .0012, .002)],
        [(0.078, 0.100, -0.032, .015, .011), (0.136, 0.074, -0.016, .013, .009),
         (0.186, 0.036, 0.006, .008, .006), (0.214, -0.008, 0.018, .002, .003)],
        [(0.035, 0.128, 0.088, .017, .012), (0.108, 0.102, 0.104, .015, .010),
         (0.170, 0.064, 0.118, .009, .006), (0.205, 0.018, 0.128, .002, .003)],
        [(-0.105, 0.162, -0.016, .011, .008), (-0.038, 0.176, -0.046, .012, .008),
         (0.030, 0.168, -0.050, .009, .006), (0.082, 0.140, -0.034, .002, .003)],
        [(-0.080, 0.145, 0.055, .012, .009), (-0.005, 0.156, 0.072, .012, .008),
         (0.065, 0.138, 0.088, .008, .006), (0.110, 0.100, 0.100, .002, .003)],
    ]
    for spec in wind:
        hair.append(path_shell([(H((x, y, z)), w, t) for x, y, z, w, t in spec],
                               hw, n=8, subdiv=3))
    # Face-framing tapered strands outside |x| >= .072 (clear of the eyes)
    for s in (-1, 1):
        hair.append(path_shell([
            (H((s * 0.092, 0.132, -0.030)), 0.017, 0.011),
            (H((s * 0.096, 0.040, -0.038)), 0.015, 0.010),
            (H((s * 0.090, -0.045, -0.024)), 0.010, 0.007),
            (H((s * 0.076, -0.125, -0.002)), 0.002, .003),
        ], hx, n=8, subdiv=3))
        hair.append(path_shell([
            (H((s * 0.088, 0.118, -0.022)), 0.011, 0.008),
            (H((s * 0.100, 0.055, -0.028)), 0.010, 0.007),
            (H((s * 0.094, -0.010, -0.022)), 0.006, 0.005),
            (H((s * 0.078, -0.070, -0.010)), 0.0015, 0.002),
        ], hx, n=8, subdiv=3))
        # Back locks descending behind the neck
        hair.append(path_shell([
            (H((s * 0.055, 0.108, 0.090)), 0.040, 0.013),
            (H((s * 0.065, -0.005, 0.110)), 0.046, 0.012),
            (H((s * 0.088, -0.115, 0.125)), 0.032, 0.009),
            (H((s * 0.105, -0.182, 0.130)), 0.005, 0.005),
        ], hx, n=8, subdiv=3))
    # Low tied braid sweeping +X with soft swell beads
    hair.append(path_shell([
        (H((0.012, 0.052, 0.100)), 0.019, 0.014),
        (H((0.075, 0.028, 0.120)), 0.022, 0.013),
        (H((0.145, -0.008, 0.135)), 0.018, 0.011),
        (H((0.210, -0.048, 0.142)), 0.010, 0.008),
        (H((0.255, -0.080, 0.138)), 0.002, 0.003),
    ], hw, n=8, subdiv=3))
    for x, y, z, r in [(0.058, 0.036, 0.116, 0.019), (0.112, 0.012, 0.130, 0.017),
                       (0.176, -0.028, 0.140, 0.014)]:
        hair.append(ellipsoid_shell((x, y, z), (r * 1.15, r * 0.85, r * 0.9), H, 8, 5))
    add('WindSweptHair', hair, M['hair'])
    add('HairTie', [torus_shell((0.020, 0.046, 0.108), 0.021, 0.021, 0.004,
                                10, 5, H)], M['strap'])

    # --- 6. Layered soft scarf + two thin wavy pointed ribbons --------------
    scarf_root = U((0.058, 1.444, -0.028))
    add('ScarfWrap', [
        cloth_band_shell(U((0.000, 1.456, -0.020)), 0.084, 0.076, 0.010, 0.022,
                         22, 8, U, (0.14, 0.04, 0.0), 0.006, 0.4),
        cloth_band_shell(U((0.000, 1.439, -0.018)), 0.081, 0.073, 0.009, 0.019,
                         20, 8, U, (0.22, -0.05, 0.04), 0.005, 1.7),
        cloth_band_shell(U((0.000, 1.422, -0.014)), 0.077, 0.069, 0.008, 0.015,
                         20, 8, U, (0.28, 0.04, -0.03), 0.004, 2.5),
        # Short front draped fold falling over the chest (p11 swatch detail)
        path_shell([
            (U((-0.030, 1.442, -0.082)), 0.018, 0.005),
            (U((-0.008, 1.398, -0.098)), 0.020, 0.004),
            (U((0.014, 1.342, -0.104)), 0.014, 0.003),
            (U((0.026, 1.292, -0.104)), 0.003, 0.0015),
        ], wx, n=8, subdiv=3, pleats=1, pleat_depth=0.15),
    ], M['scarf'])
    add('ScarfFoldShade', [
        cloth_band_shell(U((0.000, 1.430, -0.016)), 0.074, 0.067, 0.006, 0.010,
                         18, 6, U, (0.26, 0, 0), 0.004, 0.9),
    ], M['scarfShade'])
    # Two thin gently rippling pointed ribbons with a clear fork gap
    add('ScarfTails', [
        path_shell([
            (scarf_root + Vector((0.000, 0.000, 0.000)), 0.012, 0.0030),
            (scarf_root + Vector((0.090, 0.020, -0.028)), 0.011, 0.0028),
            (scarf_root + Vector((0.195, 0.008, -0.064)), 0.010, 0.0024),
            (scarf_root + Vector((0.295, -0.016, -0.094)), 0.007, 0.0020),
            (scarf_root + Vector((0.385, -0.004, -0.112)), 0.004, 0.0014),
            (scarf_root + Vector((0.435, -0.024, -0.120)), 0.0010, 0.0007),
        ], hw, n=8, subdiv=4),
        path_shell([
            (scarf_root + Vector((0.010, -0.016, 0.004)), 0.011, 0.0028),
            (scarf_root + Vector((0.095, -0.068, -0.030)), 0.010, 0.0026),
            (scarf_root + Vector((0.190, -0.150, -0.070)), 0.009, 0.0023),
            (scarf_root + Vector((0.280, -0.232, -0.102)), 0.006, 0.0018),
            (scarf_root + Vector((0.355, -0.296, -0.122)), 0.003, 0.0012),
            (scarf_root + Vector((0.390, -0.330, -0.130)), 0.0010, 0.0007),
        ], hw, n=8, subdiv=4),
    ], M['scarf'])
    add('ScarfTailFold', [path_shell([
        (scarf_root + Vector((0.020, -0.034, -0.014)), 0.006, 0.0018),
        (scarf_root + Vector((0.150, -0.120, -0.062)), 0.005, 0.0016),
        (scarf_root + Vector((0.275, -0.220, -0.102)), 0.003, 0.0012),
        (scarf_root + Vector((0.370, -0.312, -0.126)), 0.0008, 0.0006),
    ], hw, n=6, subdiv=3)], M['scarfShade'])

    # --- 7. Continuous tailored sleeves, cuffs, fingerless gloves -----------
    sleeves, seams = [], []
    for s, sh, el, ha in ((1, shoulder_r, elbow_r, hand_r),
                          (-1, shoulder_l, elbow_l, hand_l)):
        root = U((s * 0.112, 1.412, 0.002))
        mid_u = root.lerp(el, 0.48) + Vector((s * 0.014, 0.006, -0.010))
        mid_l = el.lerp(ha, 0.52) + Vector((s * 0.003, 0.000, -0.006))
        # Z is the stable width axis through the near-horizontal shoulder segment
        sleeves.append(path_shell([
            (root, 0.062, 0.060),
            (sh + Vector((0, 0.002, 0)), 0.054, 0.053),
            (mid_u, 0.047, 0.046),
            (el, 0.042, 0.041),
            (mid_l, 0.036, 0.035),
            (ha + Vector((0, 0.010, 0)), 0.029, 0.029),
        ], wz, n=12, subdiv=3, pleats=1, pleat_depth=0.07))
        # Outer sleeve seam piping (tailoring detail, not a hard elbow ring)
        seams.append(path_shell([
            (root + Uv((s * 0.052, 0.02, 0)), 0.0016, 0.0014),
            (mid_u + Uv((s * 0.044, 0, 0)), 0.0015, 0.0014),
            (el + Uv((s * 0.039, 0, 0)), 0.0014, 0.0013),
            (mid_l + Uv((s * 0.033, 0, 0)), 0.0013, 0.0012),
        ], wz, n=6, subdiv=3))
    add('Sleeves', sleeves, M['coatSlate'])
    add('SleeveSeams', seams, M['coatDark'])
    cuffs = []
    for el, ha in ((elbow_r, hand_r), (elbow_l, hand_l)):
        cuffs.append(torus_shell(el.lerp(ha, 0.80), 0.034, 0.034, 0.009, 12, 6))
        cuffs.append(path_shell([
            (el.lerp(ha, 0.76), 0.036, 0.036),
            (ha + Vector((0, 0.010, 0)), 0.031, 0.031),
        ], wz, n=10, subdiv=3))
    add('GauntletCuffs', cuffs, M['coatDark'])
    hand_r_dir = (hand_r - elbow_r).normalized()
    hand_l_dir = sword_dir
    add('Gloves', [
        path_shell([(hand_r - hand_r_dir * 0.032, 0.031, 0.031),
                    (hand_r + hand_r_dir * 0.025, 0.028, 0.023),
                    (hand_r + hand_r_dir * 0.060, 0.024, 0.017)], wz, n=10, subdiv=3),
        path_shell([(hand_l - hand_l_dir * 0.032, 0.032, 0.032),
                    (hand_l + hand_l_dir * 0.025, 0.029, 0.024),
                    (hand_l + hand_l_dir * 0.060, 0.025, 0.018)], wz, n=10, subdiv=3),
        box_shell(hand_r + hand_r_dir * 0.042, (0.024, 0.010, 0.009), 0.3, 2),
        box_shell(hand_l + hand_l_dir * 0.042, (0.024, 0.010, 0.009), 0.3, 2),
    ], M['leather'])
    add('GloveStraps', [
        torus_shell(hand_r - hand_r_dir * 0.018, 0.032, 0.032, 0.004, 10, 5),
        torus_shell(hand_l - hand_l_dir * 0.018, 0.033, 0.033, 0.004, 10, 5),
    ], M['strap'])
    add('Fingers', [
        ellipsoid_shell(hand_r + hand_r_dir * 0.070, (0.020, 0.012, 0.012), None, 8, 5),
        ellipsoid_shell(hand_l + hand_l_dir * 0.070, (0.020, 0.012, 0.012), None, 8, 5),
    ], M['skin'])

    # --- 8. Thin dark iron sword with brass crossguard -----------------------
    guard_c = hand_l + sword_dir * 0.065
    pommel_c = hand_l - sword_dir * 0.085
    tip_c = guard_c + sword_dir * 0.660
    add('SwordGrip', [path_shell([
        (pommel_c, 0.011, 0.011), (hand_l, 0.013, 0.013), (guard_c, 0.012, 0.012)
    ], sword_width, n=10, subdiv=3)], M['leather'])
    add('SwordFittings', [
        ellipsoid_shell(pommel_c, (0.018, 0.018, 0.018), None, 10, 6),
        path_shell([(guard_c - sword_dir * 0.015, 0.016, 0.016),
                    (guard_c - sword_dir * 0.004, 0.018, 0.018)], sword_width, n=10, subdiv=2),
    ], M['brass'])
    add('SwordCrossguard', [path_shell([
        (guard_c - sword_width * 0.094 - sword_dir * 0.022, 0.005, 0.010),
        (guard_c - sword_width * 0.052, 0.010, 0.013),
        (guard_c, 0.013, 0.016),
        (guard_c + sword_width * 0.052, 0.010, 0.013),
        (guard_c + sword_width * 0.094 - sword_dir * 0.022, 0.005, 0.010),
    ], sword_dir, n=8, subdiv=3)], M['brass'])
    add('SwordBlade', [path_shell([
        (guard_c, 0.020, 0.0048),
        (guard_c.lerp(tip_c, 0.25), 0.017, 0.0043),
        (guard_c.lerp(tip_c, 0.60), 0.011, 0.0030),
        (guard_c.lerp(tip_c, 0.88), 0.005, 0.0018),
        (tip_c, 0.0010, 0.0008),
    ], sword_width, n=6, subdiv=3)], M['iron'])
    add('SwordEdge', [path_shell([
        (guard_c + sword_width * 0.016, 0.0018, 0.0014),
        (guard_c.lerp(tip_c, 0.45) + sword_width * 0.012, 0.0016, 0.0012),
        (guard_c.lerp(tip_c, 0.85) + sword_width * 0.004, 0.0010, 0.0009),
    ], sword_width, n=6, subdiv=3)], M['steel'])

    # --- 9. Articulated legs + thigh-high strapped boots ---------------------
    front = Vector((0, 0, -1))
    for side, hip, knee, ankle in (('R', hip_r, knee_r, ankle_r),
                                   ('L', hip_l, knee_l, ankle_l)):
        add(f'Thigh.{side}', [path_shell([
            (hip + Vector((0, -0.010, 0)), 0.060, 0.056),
            (hip.lerp(knee, 0.50), 0.054, 0.050),
            (knee + Vector((0, 0.010, 0)), 0.046, 0.044),
        ], Vector((1, 0, 0)), n=12, subdiv=3)], M['cloth'])
        boot_top = hip.lerp(knee, 0.20)
        add(f'BootUpper.{side}', [path_shell([
            (boot_top, 0.060, 0.057),
            (boot_top.lerp(knee, 0.42), 0.056, 0.053),
            (knee + Vector((0, 0.012, 0)), 0.049, 0.047),
        ], Vector((1, 0, 0)), n=12, subdiv=3, pleats=1, pleat_depth=0.06)], M['boot'])
        add(f'BootLower.{side}', [path_shell([
            (knee - Vector((0, 0.006, 0)), 0.048, 0.046),
            (knee.lerp(ankle, 0.40), 0.045, 0.043),   # calf swell
            (knee.lerp(ankle, 0.78), 0.038, 0.038),
            (ankle, 0.034, 0.035),
        ], Vector((1, 0, 0)), n=12, subdiv=3, pleats=1, pleat_depth=0.06)], M['boot'])
        add(f'BootCuffs.{side}', [
            torus_shell(boot_top + Vector((0, 0.004, 0)), 0.059, 0.056, 0.008, 14, 6),
            torus_shell(knee + Vector((0, 0.004, 0)), 0.048, 0.046, 0.008, 14, 6),
            # Knee guard pad
            ellipsoid_shell(tuple(knee + front * 0.043), (0.031, 0.036, 0.012), None, 8, 5),
        ], M['coatDark'])
        strap_shells = [
            path_shell([
                (boot_top.lerp(knee, 0.32) + front * 0.052 + Vector((-0.050, 0.006, 0)), 0.006, 0.005),
                (boot_top.lerp(knee, 0.32) + front * 0.060, 0.007, 0.005),
                (boot_top.lerp(knee, 0.32) + front * 0.052 + Vector((0.050, -0.006, 0)), 0.006, 0.005),
            ], Vector((0, 1, 0)), n=6, subdiv=3),
            path_shell([
                (knee.lerp(ankle, 0.30) + front * 0.043 + Vector((-0.040, 0, 0)), 0.0055, 0.0045),
                (knee.lerp(ankle, 0.30) + front * 0.048, 0.0065, 0.0045),
                (knee.lerp(ankle, 0.30) + front * 0.043 + Vector((0.040, 0, 0)), 0.0055, 0.0045),
            ], Vector((0, 1, 0)), n=6, subdiv=3),
            path_shell([
                (boot_top + front * 0.054, 0.0035, 0.0028),
                (knee + front * 0.045, 0.0035, 0.0028),
                (ankle + front * 0.033, 0.0028, 0.0025),
            ], Vector((1, 0, 0)), n=6, subdiv=3),
        ]
        add(f'BootStraps.{side}', strap_shells, M['strap'])
        add(f'BootBuckles.{side}',
            buckle_shells(boot_top.lerp(knee, 0.32) + front * 0.064, 0.023, 0.017, 0.007, 0.004)
            + buckle_shells(knee.lerp(ankle, 0.30) + front * 0.052, 0.021, 0.015, 0.007, 0.004),
            M['brass'])
        foot_x = ankle.x
        toe_shift = 0.022 if side == 'R' else -0.028   # slight outward toe turn
        add(f'BootFoot.{side}', [path_shell([
            (Vector((foot_x, 0.086, ankle.z + 0.022)), 0.039, 0.042),
            (Vector((foot_x + toe_shift * 0.3, 0.068, ankle.z - 0.055)), 0.040, 0.031),
            (Vector((foot_x + toe_shift * 0.7, 0.056, ankle.z - 0.155)), 0.035, 0.021),
            (Vector((foot_x + toe_shift, 0.054, ankle.z - 0.195)), 0.021, 0.015),
        ], Vector((1, 0, 0)), n=10, subdiv=3)], M['boot'])
        sole_z0, sole_z1 = ankle.z - 0.205, ankle.z + 0.070
        add(f'BootSole.{side}', [
            box_shell(Vector((foot_x + toe_shift * 0.45, 0.038, (sole_z0 + sole_z1) * 0.5)),
                      (0.039, 0.010, (sole_z1 - sole_z0) * 0.5), 0.18, 3),
            box_shell(Vector((foot_x, 0.052, ankle.z + 0.042)), (0.032, 0.024, 0.028), 0.18, 3),
        ], M['sole'])

    # --- 10. Deterministic micro-variation + sole/height normalisation ------
    hair_obj = next(o for o in parts if o.name == 'WindSweptHair')
    for v in hair_obj.data.vertices:
        v.co += Vector(((rng.random() - 0.5) * 0.0006,
                        (rng.random() - 0.5) * 0.0005,
                        (rng.random() - 0.5) * 0.0006))
    hair_obj.data.update()

    def all_points():
        for obj in parts:
            for v in obj.data.vertices:
                yield obj.matrix_world @ v.co

    pts = list(all_points())
    min_y = min(p.y for p in pts)
    for obj in parts:
        for v in obj.data.vertices:
            v.co.y -= min_y
        obj.data.update()
    pts = list(all_points())
    height = max(p.y for p in pts)
    assert 1.60 <= height <= 1.85, f'unexpected pre-normalisation height {height:.4f}'
    scale = 1.732 / height
    for obj in parts:
        for v in obj.data.vertices:
            v.co *= scale
        obj.data.update()

    pts = list(all_points())
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    tri_count = vertex_count = 0
    for obj in parts:
        obj.data.calc_loop_triangles()
        tri_count += len(obj.data.loop_triangles)
        vertex_count += len(obj.data.vertices)
    materials_used = []
    for obj in parts:
        for mat in obj.data.materials:
            if mat not in materials_used:
                materials_used.append(mat)

    # --- 11. Moody studio rig (slate-blue moon key + warm fire rim) ---------
    world = bpy.data.worlds.new('Moonlit studio')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (0.024, 0.035, 0.055, 1.0)
    bg.inputs['Strength'].default_value = 1.0
    center = (bmin + bmax) * 0.5

    def aim(obj, target):
        z_axis = (obj.location - Vector(target)).normalized()
        x_axis = Vector((0, 1, 0)).cross(z_axis).normalized()
        y_axis = z_axis.cross(x_axis).normalized()
        obj.rotation_euler = Matrix((x_axis, y_axis, z_axis)).transposed().to_euler()

    light_specs = [
        ('MoonKey', Vector((2.0, 2.2, -2.4)), (0.68, 0.80, 1.00), 340.0, 1.8),
        ('MoonFill', Vector((-1.5, 1.2, -2.6)), (0.55, 0.68, 0.88), 95.0, 2.6),
        ('FireRim', Vector((-1.9, 1.7, 1.9)), (1.00, 0.54, 0.26), 290.0, 1.2),
        ('FaceSoft', Vector((0.3, 1.7, -2.5)), (0.82, 0.86, 0.96), 60.0, 1.6),
    ]
    for name, pos, color, energy, size in light_specs:
        ld = bpy.data.lights.new(name, type='AREA')
        ld.color, ld.energy, ld.size = color, energy, size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = center + pos
        lo.visible_camera = False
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
    scene.render.resolution_x, scene.render.resolution_y = 720, 900
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - High Contrast'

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
        frame = cam_data.view_frame(scene=scene)
        fw = max(p.x for p in frame) - min(p.x for p in frame)
        fh = max(p.y for p in frame) - min(p.y for p in frame)
        cam_data.ortho_scale *= max((w * 1.14) / fw, (h * 1.14) / fh)
        cam.location += cam.rotation_euler.to_matrix() @ Vector(((lo_x + hi_x) * 0.5,
                                                                 (lo_y + hi_y) * 0.5, 0.0))
        print(f'view {vname}: ortho_scale={cam_data.ortho_scale:.3f} w={w:.3f} h={h:.3f}', flush=True)
        fp = out / f'heroine_{vname}.png'
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        view_files[vname] = fp.name

    # --- 12. Exports (glTF coordinates preserved: export_yup=False) ---------
    glb_path = out / 'heroine.glb'
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path), export_format='GLB', use_selection=False,
        export_apply=True, export_yup=False, export_materials='EXPORT',
        export_normals=True, export_texcoords=False, export_lights=False,
        export_cameras=False, export_extras=True,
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
                'base_color_linear': [round(c, 5) for c in
                                      m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value[:3]],
                'roughness': round(m.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value, 3),
                'metallic': round(m.node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value, 3),
            }
            for m in materials_used
        ],
        'conventions': {
            'handedness': 'right-handed', 'units': 'metres', 'winding': 'GL_CCW',
            'up': '+Y', 'front': '-Z', 'sole_y': 0.0,
            'height_range_m': [1.70, 1.74],
            'pose': 'contrapposto: weight on +X leg, upper-body Ry(0.16)*Rz(0.075), head tilt -0.06',
            'screen_left': '+X (scarf tails and hair stream +X)',
            'screen_right': '-X (sword in -X hand, ~35 deg down-right)',
            'gltf_export_yup': False,
        },
        'files': {
            'glb': glb_path.name, 'blend': blend_path.name,
            'manifest': 'heroine_manifest.json', 'views': view_files,
        },
    }
    (out / 'heroine_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'HEROINE OK: {len(parts)} parts, {tri_count} tris, {len(materials_used)} materials, '
          f'height {bmax.y - bmin.y:.4f} m, sole {bmin.y:.5f}', flush=True)
    return manifest
