"""After Ash — CC BY 4.0 Onizaki-base heroine asset studio.

Executed ONLY by the GitHub Actions Blender job (bpy==4.3.0, numpy<2, Pillow
on ubuntu-24.04). Never run Blender locally.

Base mesh & textures: "Genshin Style Anime Female Base Mesh For Blender" by
David Onizaki (@donizaki), CC BY 4.0. See assets/onizaki/THIRD_PARTY.md.
Wardrobe parts: assets/wardrobe/mara.npz and mara_stage.npz (fitted to base).

Coordinate contract (matches native/src/scene/figure.cpp):
  right-handed, metres, +Y up, GL_CCW, figure front = -Z, sole at y = 0,
  height 1.732 m, contrapposto stance. Source +Z forward is flipped to -Z
  with reversed triangle winding; uniform scale 1.732 / source_height.

Exports:
  out/heroine.glb              glTF 2.0 binary, PBR + embedded painted face/body textures
  out/heroine.blend            editable Blender 4.3 scene
  out/heroine_manifest.json    bounds, part/tri counts, materials, attribution, conventions
  out/heroine_{front,three_quarter,side,back}.png   Cycles CPU studio previews
"""
from __future__ import annotations

import json
import math
import random
from math import cos, pi, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image

SEED = 20261228
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'assets'
SCALE = 1.732 / 1.934694  # Onizaki base source height -> 1.732 m


# ----------------------------------------------------------------------------
# Shared procedural contrapposto warp — applied to base, wardrobe AND coat so
# every part stays fitted without a rig.
# ----------------------------------------------------------------------------
def _ss(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def pose(p, drop_arms=True):
    """Smooth contrapposto warp in scaled -Z-front coordinates.

    ``drop_arms=False`` is used for torso-centred garments: the A-pose arm drop
    rotates anything with |x| > 0.135, which would pinch the coat's waist and
    sides instead of following the body's torso.
    """
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    # 1. Drop the source's wide A-pose arms down to a relaxed sword/freeside stance
    if drop_arms:
        s = 1.0 if x >= 0.0 else -1.0
        w = _ss(0.135, 0.195, abs(x)) * _ss(0.88, 1.00, y)
        dx, dy = x - s * 0.145, y - 1.345
        ang = -s * 0.62 * w
        ca, sa = cos(ang), sin(ang)
        x = s * 0.145 + dx * ca - dy * sa
        y = 1.345 + dx * sa + dy * ca
        z = z - 0.045 * w * (1.0 if s < 0 else 0.25)
    # 2. Upper-body counter-twist / shoulder tilt about waist y=0.90
    wu = _ss(0.86, 1.08, y)
    q = Matrix.Rotation(0.09 * wu, 3, 'Z') @ Matrix.Rotation(0.16 * wu, 3, 'Y') @ Vector((x, y - 0.90, z))
    x, y, z = q.x, q.y + 0.90, q.z
    # 3. Hip shift toward the planted +X leg
    x += 0.022 * _ss(0.70, 0.88, y) * (1.0 - _ss(0.92, 1.10, y))
    # 4. -X leg stepped forward with a slight outward angle
    wl = _ss(0.02, -0.05, x) * (1.0 - _ss(0.72, 0.92, y))
    z -= 0.080 * wl
    x -= 0.014 * wl
    # 5. Head turned slightly toward camera + gentle tilt
    wh = _ss(1.46, 1.58, y)
    q = Matrix.Rotation(-0.09 * wh, 3, 'Z') @ Matrix.Rotation(-0.13 * wh, 3, 'Y') @ Vector((x, y - 1.52, z))
    return Vector((q.x, q.y + 1.52, q.z))


# ----------------------------------------------------------------------------
# Lofted-shell builders (no bmesh: pip bpy wheel omits the bmesh module)
# ----------------------------------------------------------------------------
def ellipse_ring(center, u, v, ru, rv, n=10):
    return [center + u * (ru * cos(2 * pi * k / n)) + v * (rv * sin(2 * pi * k / n))
            for k in range(n)]


def _cr(p0, p1, p2, p3, t):
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)


def smooth_stations(stations, subdiv=2):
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


def path_shell(stations, width_axis, n=8, subdiv=2, pleats=0, pleat_depth=0.0):
    stations = smooth_stations(stations, subdiv)
    rings, count, w0 = [], len(stations), Vector(width_axis)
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
    rings = []
    for x, y, z, rx, rz, yaw in sections:
        c = Vector((x, y, z))
        u = Vector((cos(yaw), 0, sin(yaw)))
        v = Vector((sin(yaw), 0, -cos(yaw)))  # u x v = +Y
        ring = ellipse_ring(c, u, v, max(rx, 0.0006), max(rz, 0.0006), n)
        if folds:
            for k in range(n):
                fac = 1.0 + folds * sin(3 * (2 * pi * k / n) + 2.1 * y)
                ring[k] = c + (ring[k] - c) * fac
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def torus_shell(center, rx, rz, tube, n_ring=16, n_tube=5, transform=None, tilt=(0, 0, 0)):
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
                     n_ring=18, n_tube=6, transform=None, tilt=(0, 0, 0),
                     wave=0.004, phase=0.0):
    tilt_m = (Matrix.Rotation(tilt[0], 3, 'X') @ Matrix.Rotation(tilt[1], 3, 'Y')
              @ Matrix.Rotation(tilt[2], 3, 'Z'))
    rings = []
    for i in range(n_ring):
        a = 2 * pi * i / n_ring
        c = Vector(center) + tilt_m @ Vector((rx * cos(a), wave * sin(2 * a + phase), rz * sin(a)))
        radial = (tilt_m @ Vector((cos(a), 0, sin(a)))).normalized()
        up = (tilt_m @ Vector((0, 1, 0))).normalized()
        rings.append(ellipse_ring(c, radial, up, half_radial, half_height, n_tube))
    if transform is not None:
        rings = [[transform(p) for p in ring] for ring in rings]
    return (rings, True)


def ellipsoid_shell(center, radii, transform=None, n=8, rows=5):
    c0, (rx, ry, rz) = Vector(center), radii
    rings = []
    for j in range(rows + 1):
        t = -pi / 2 + 0.08 + (pi - 0.16) * j / rows
        r = cos(t)
        ring = [c0 + Vector((rx * r * cos(2 * pi * k / n), ry * sin(t), rz * r * sin(2 * pi * k / n)))
                for k in range(n)]
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def box_shell(center, half, chamfer=0.22, n_steps=2, transform=None):
    c0 = Vector(center)
    hx, hy, hz = half
    q = chamfer
    outline = [Vector((hx, 0, hz * (1 - q))), Vector((hx * (1 - q), 0, hz)),
               Vector((-hx * (1 - q), 0, hz)), Vector((-hx, 0, hz * (1 - q))),
               Vector((-hx, 0, -hz * (1 - q))), Vector((-hx * (1 - q), 0, -hz)),
               Vector((hx * (1 - q), 0, -hz)), Vector((hx, 0, -hz * (1 - q)))]
    rings = []
    for j in range(n_steps):
        f = -1.0 + 2.0 * j / (n_steps - 1)
        swell = 1.0 - 0.08 * f * f
        ring = [c0 + Vector((p.x * swell, hy * f, p.z * swell)) for p in outline]
        if transform is not None:
            ring = [transform(p) for p in ring]
        rings.append(ring)
    return (rings, False)


def skin_envelope_shells(offset=0.024):
    """Outward-offset copy of the CC BY 4.0 body-skin triangles (neutral frame).

    Using the base mesh's own topology and vertex normals guarantees that no
    unpainted skin can poke through the dark fitted undersuit from any angle,
    even under the stronger contrapposto warp. Hand/finger triangles are omitted
    so the fingerless gloves still show bare fingertips; face/neck (material 0)
    are untouched.
    """
    d = np.load(ASSETS / 'onizaki/base.npz', allow_pickle=False)
    p = d['p'].astype(np.float64).copy()
    p[:, 2] *= -1.0
    p *= SCALE
    n = d['n'].astype(np.float64).copy()
    n[:, 2] *= -1.0
    tri = d['i'].astype(np.int32)[:, [0, 2, 1]]
    mat = d['material'].astype(np.int32)
    keep = (mat == 1) & ~np.all(np.abs(p[tri, 0]) > 0.440, axis=1)
    used, inv = np.unique(tri[keep].ravel(), return_inverse=True)
    pos = p[used] + n[used] * offset
    return [tuple(pose(row)) for row in pos], inv.reshape(-1, 3).tolist()


def make_shells(name, shells, material, transform=None):
    verts, faces = [], []
    for rings, closed_loop in shells:
        n = len(rings[0])
        start = len(verts)
        for ring in rings:
            for p in ring:
                verts.append(tuple(transform(p) if transform is not None else p))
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
# Matte PBR palette + procedural fabric weave/grain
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


def make_texture_material(name, png_path, roughness=0.88, tint=(0.82, 0.80, 0.79)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value = roughness
    if 'Specular IOR Level' in bs.inputs:
        bs.inputs['Specular IOR Level'].default_value = 0.22
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(png_path), check_existing=True)
    mix = nt.nodes.new('ShaderNodeMixRGB')
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1.0
    mix.inputs[2].default_value = (*tint, 1.0)
    nt.links.new(tex.outputs['Color'], mix.inputs[1])
    nt.links.new(mix.outputs['Color'], bs.inputs['Base Color'])
    return m


def palette(face_png, body_png):
    return {
        'coat': make_material('CoatCharcoal', '22252a', 0.91, 0.02, 0.18, 240),
        'coatSlate': make_material('CoatSlate', '31363e', 0.89, 0.03, 0.16, 230),
        'coatDark': make_material('CoatNearBlack', '191c21', 0.93, 0.01, 0.16, 210),
        'cloth': make_material('Undersuit', '1b1e23', 0.94, 0.0, 0.20, 260),
        'leather': make_material('LeatherDark', '2a231e', 0.78, 0.02, 0.22, 160),
        'strap': make_material('LeatherStrap', '453428', 0.76, 0.02, 0.20, 170),
        'boot': make_material('BootLeather', '272120', 0.74, 0.03, 0.20, 150),
        'sole': make_material('BootSole', '141517', 0.92, 0.0, 0.10, 120),
        'scarf': make_material('ScarfCrimson', 'a8232b', 0.94, 0.0, 0.24, 300),
        'scarfShade': make_material('ScarfFold', '831b22', 0.95, 0.0, 0.24, 300),
        'hair': make_material('HairCharcoal', '16171c', 0.64, 0.04, 0.08, 260),
        'iron': make_material('IronDark', '22262c', 0.48, 0.84, 0.06, 140),
        'steel': make_material('SteelEdge', '6f7882', 0.36, 0.88),
        'brass': make_material('BrassTrim', '997746', 0.46, 0.82, 0.05, 140),
        'face': make_texture_material('OnizakiFace', face_png, 0.88, (0.82, 0.80, 0.79)),
        'body': make_texture_material('OnizakiBody', body_png, 0.88, (0.70, 0.68, 0.66)),
    }


def stage_material(name, M):
    """Recolour fitted mara_stage/mara parts to the After Ash charcoal/crimson palette."""
    low = name.lower()
    if 'brass' in low or 'clasp' in low or 'keeper' in low:
        return M['brass']
    if 'hair' in low:
        return M['hair']
    if 'scarf' in low:
        return M['scarf']
    if 'sole' in low:
        return M['sole']
    if 'girdle' in low or 'glovelet' in low or 'leather' in low or 'cuffbinding' in low:
        return M['leather']
    if 'strap' in low or 'stay' in low or 'garter' in low or 'welt' in low:
        return M['strap']
    if 'ink' in low or 'oxblood' in low:
        return M['coatDark']
    return M['coat']


# ----------------------------------------------------------------------------
# Load CC BY 4.0 Onizaki base + fitted wardrobe buffers
# ----------------------------------------------------------------------------
def load_base(M, parts):
    """Build the textured Onizaki base mesh (Z-flip + winding flip + scale + pose)."""
    d = np.load(ASSETS / 'onizaki/base.npz', allow_pickle=False)
    p = d['p'].astype(np.float64).copy()
    p[:, 2] *= -1.0
    p *= SCALE
    uv = d['uv'].astype(np.float32)
    tri = d['i'].astype(np.int32)[:, [0, 2, 1]]  # reflection -> reverse winding
    mat = d['material'].astype(np.int32)
    verts = []
    for v in p:
        verts.append(tuple(pose(v)))
    mesh = bpy.data.meshes.new('OnizakiBase')
    mesh.from_pydata(verts, [], tri.tolist())
    mesh.materials.append(M['face'])   # 0: Head Skin
    mesh.materials.append(M['body'])   # 1: Body Skin
    uv_layer = mesh.uv_layers.new(name='UVMap')
    for poly in mesh.polygons:
        poly.material_index = int(mat[poly.index])
        poly.use_smooth = True
        for li in poly.loop_indices:
            uv_layer.data[li].uv = (float(uv[mesh.loops[li].vertex_index, 0]),
                                    float(uv[mesh.loops[li].vertex_index, 1]))
    mesh.update()
    obj = bpy.data.objects.new('OnizakiBase', mesh)
    bpy.context.scene.collection.objects.link(obj)
    parts.append(obj)


def load_wardrobe(M, parts):
    """Load selected fitted hair/scarf/wardrobe parts from mara_stage / mara."""
    wanted = [
        # Anime hair cap, full 8-lock fringe, temple strands, crown wisp, keeper
        ('mara_stage', 'head_hair_crown'),
        ('mara_stage', 'head_hair_wisp_crown'),
        ('mara_stage', 'head_brass_keeper'),
    ]
    wanted += [('mara_stage', f'head_hair_bang{i:02d}') for i in range(8)]
    wanted += [('mara_stage', f'head_hair_temple{i:02d}') for i in (0, 1, 3, 4)]
    wanted += [
        # Footwear shells and soles aligned with the base feet
        ('mara_stage', 'footL_leather_Upper'), ('mara_stage', 'footL_sole_Platform'),
        ('mara_stage', 'footR_leather_Upper'), ('mara_stage', 'footR_sole_Platform'),
        # Layered crimson scarf wrap/knot/tail and leather hip girdle
        ('mara', 'torso_scarf_wrap'), ('mara', 'torso_scarf_knot'),
        ('mara', 'scarf_scarf_tail'), ('mara', 'hips_leather_girdle'),
        ('mara', 'hips_brass_clasp'),
    ]
    cache = {}
    for src, name in wanted:
        if src not in cache:
            cache[src] = np.load(ASSETS / f'wardrobe/{src}.npz', allow_pickle=False)
        d = cache[src]
        v = d[name + '_v'].astype(np.float64).copy()
        v[:, 2] *= -1.0
        # mara/mara_stage are baked to Ashfall's fitted base (~1/1.20 of raw
        # base.npz height); bring them back into the raw base frame.
        v *= SCALE * 1.20
        tri = d[name + '_i'].astype(np.int32).reshape(-1, 3)[:, [0, 2, 1]]
        verts = [tuple(pose(row[:3])) for row in v]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], tri.tolist())
        mesh.materials.append(stage_material(name, M))
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        for poly in mesh.polygons:
            poly.use_smooth = True
        parts.append(obj)


def prepare_dark_eyes(out: Path) -> Path:
    """Copy Character_Face.png with grey iris pixels darkened to match p3."""
    src = ASSETS / 'onizaki/Character_Face.png'
    dst = out / 'Character_Face_dark.png'
    im = Image.open(src).convert('RGB')
    arr = np.array(im)
    mask = ((np.abs(arr[:, :, 0].astype(np.int16) - 166) <= 6)
            & (np.abs(arr[:, :, 1].astype(np.int16) - 151) <= 6)
            & (np.abs(arr[:, :, 2].astype(np.int16) - 144) <= 6))
    arr[mask] = (26, 30, 38)
    Image.fromarray(arr).save(dst)
    return dst


# ----------------------------------------------------------------------------
# Heroine build
# ----------------------------------------------------------------------------
def build_heroine(out: Path, quality: str = 'final') -> dict:
    rng = random.Random(SEED)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    face_png = prepare_dark_eyes(out)
    M = palette(face_png, ASSETS / 'onizaki/Character_Body.png')
    parts = []

    def pose_torso(p):
        return pose(p, drop_arms=False)

    def add(name, shells, mat, transform=pose):
        obj = make_shells(name, shells, mat, transform=transform)
        parts.append(obj)
        return obj

    def add_torso(name, shells, mat):
        return add(name, shells, mat, transform=pose_torso)

    # Load the CC BY 4.0 anime base and fitted wardrobe first
    load_base(M, parts)
    load_wardrobe(M, parts)

    # Fitted dark undersuit skin envelope: 2.4 cm outside all body skin,
    # omitting fingers so the fingerless gloves still expose the fingertips.
    env_v, env_f = skin_envelope_shells(0.024)
    env_mesh = bpy.data.meshes.new('UndersuitEnvelope')
    env_mesh.from_pydata(env_v, [], env_f)
    env_mesh.materials.append(M['cloth'])
    env_mesh.update()
    env_obj = bpy.data.objects.new('UndersuitEnvelope', env_mesh)
    bpy.context.scene.collection.objects.link(env_obj)
    for poly in env_mesh.polygons:
        poly.use_smooth = True
    parts.append(env_obj)

    # Fit reference points in the neutral scaled frame (before pose warp)
    hand_l_neutral = Vector((-0.475, 1.045, 0.020))   # -X / screen-right sword hand
    sword_hand = pose(hand_l_neutral)
    # Sword angled ~35 deg down-right on screen (screen right = -X)
    sword_dir = Vector((-0.55, -0.80, -0.24)).normalized()
    sword_width = (Vector((1, 0, 0)) - sword_dir * sword_dir.x).normalized()
    guard_c = sword_hand + sword_dir * 0.062
    pommel_c = sword_hand - sword_dir * 0.082
    tip_c = guard_c + sword_dir * 0.650

    # --- 1. Tailored charcoal long coat bodice + shoulder yoke ---------------
    # Sections 2-4 cm outside the base body's waist, chest and shoulder shelf
    # so the pose warp cannot reveal the skin envelope underneath.
    add_torso('CoatBodice', [vertical_shell([
        (0.000, 0.875, 0.006, 0.226, 0.152, 0.0),
        (0.000, 0.940, -0.009, 0.208, 0.144, 0.0),
        (0.000, 1.010, -0.029, 0.182, 0.132, 0.0),
        (0.000, 1.110, -0.040, 0.174, 0.126, 0.0),   # cinched waist
        (0.000, 1.195, -0.034, 0.186, 0.136, 0.0),
        (0.000, 1.285, -0.026, 0.198, 0.144, 0.0),   # chest
        (0.000, 1.355, -0.004, 0.212, 0.130, 0.0),   # shoulder shelf
        (0.000, 1.395, 0.011, 0.186, 0.118, 0.0),
        (0.000, 1.422, 0.016, 0.132, 0.096, 0.0),
    ], n=12, folds=0.016)], M['coatSlate'])
    # Dark undersuit covering pelvis (posed space, safely outside the base body)
    parts.append(make_shells('UndersuitPelvis', [vertical_shell([
        (0.015, 0.720, -0.019, 0.189, 0.135, 0.0),
        (0.015, 0.820, -0.024, 0.212, 0.150, 0.0),
        (0.010, 0.900, -0.034, 0.214, 0.155, 0.0),
        (0.005, 0.980, -0.039, 0.189, 0.140, 0.0),
        (0.000, 1.030, -0.039, 0.168, 0.125, 0.0),
    ], n=12)], M['cloth'], transform=pose_torso))
    # Dark front vest panel, set proud of the bodice front so it reads clearly
    add_torso('FrontVest', [path_shell([
        (Vector((0.000, 1.410, -0.104)), 0.058, 0.009),
        (Vector((0.000, 1.310, -0.172)), 0.064, 0.009),
        (Vector((0.000, 1.200, -0.178)), 0.056, 0.009),
        (Vector((0.000, 1.110, -0.174)), 0.044, 0.008),
        (Vector((0.000, 1.010, -0.169)), 0.044, 0.008),
        (Vector((0.000, 0.900, -0.162)), 0.058, 0.007),
    ], Vector((1, 0, 0)), n=8, subdiv=2)], M['coatDark'])
    # Center-front vest seam + zipper track and pull
    add_torso('FrontZipper', [path_shell([
        (Vector((0.000, 1.340, -0.181)), 0.006, 0.0025),
        (Vector((0.000, 1.220, -0.190)), 0.005, 0.0025),
        (Vector((0.000, 1.100, -0.186)), 0.005, 0.0025),
        (Vector((0.000, 0.980, -0.178)), 0.005, 0.0025),
    ], Vector((1, 0, 0)), n=6, subdiv=2)], M['strap'])
    add_torso('ZipperPull', [box_shell((0.000, 1.265, -0.193), (0.006, 0.012, 0.004), 0.3, 2)], M['brass'])
    # Sloped shoulder yoke + clearly notched lapels framing the dark front vest
    yoke, lapels, piping = [], [], []
    for s in (-1, 1):
        yoke.append(path_shell([
            (Vector((s * 0.048, 1.425, -0.012)), 0.026, 0.011),
            (Vector((s * 0.110, 1.415, -0.032)), 0.032, 0.011),
            (Vector((s * 0.165, 1.385, -0.027)), 0.028, 0.010),
            (Vector((s * 0.200, 1.350, -0.012)), 0.014, 0.008),
        ], Vector((0, 0, 1)), n=8, subdiv=2))
        st = [
            (Vector((s * 0.072, 1.425, -0.120)), 0.020, 0.009),
            (Vector((s * 0.118, 1.395, -0.160)), 0.024, 0.009),
            (Vector((s * 0.150, 1.355, -0.176)), 0.026, 0.009),  # notch outer peak
            (Vector((s * 0.106, 1.328, -0.186)), 0.020, 0.009),  # notch step inward
            (Vector((s * 0.090, 1.260, -0.190)), 0.022, 0.008),
            (Vector((s * 0.048, 1.185, -0.190)), 0.018, 0.007),
            (Vector((s * 0.012, 1.115, -0.183)), 0.003, 0.003),
        ]
        lapels.append(path_shell(st, Vector((1, 0, 0)), n=8, subdiv=2))
        piping.append(path_shell([(p - Vector((0, 0, 1)) * 0.008, 0.0022, 0.0022)
                                  for p, _, _ in st], Vector((1, 0, 0)), n=6, subdiv=2))
    add_torso('ShoulderYoke', yoke, M['coat'])
    add_torso('Lapels', lapels, M['coat'])
    add_torso('LapelPiping', piping, M['strap'])
    add_torso('StandCollar', [cloth_band_shell((0.000, 1.425, 0.011), 0.082, 0.078,
                                         0.010, 0.018, 16, 6, tilt=(0.12, 0, 0))], M['coatDark'])
    # Three shallow coat fold ridges running down either flank of the front
    folds = []
    for s in (-1, 1):
        folds.append(path_shell([
            (Vector((s * 0.132, 1.355, -0.132)), 0.005, 0.004),
            (Vector((s * 0.145, 1.250, -0.157)), 0.009, 0.005),
            (Vector((s * 0.152, 1.160, -0.156)), 0.007, 0.004),
            (Vector((s * 0.158, 1.065, -0.145)), 0.003, 0.003),
        ], Vector((1, 0, 0)), n=6, subdiv=2))
        folds.append(path_shell([
            (Vector((s * 0.072, 1.290, -0.176)), 0.004, 0.003),
            (Vector((s * 0.078, 1.205, -0.180)), 0.007, 0.004),
            (Vector((s * 0.085, 1.125, -0.175)), 0.003, 0.003),
        ], Vector((1, 0, 0)), n=6, subdiv=2))
    add_torso('CoatFoldRidges', folds, M['coat'])

    # Signature diagonal leather bandolier across the chest (p3), proud of lapels
    add_torso('Bandolier', [path_shell([
        (Vector((-0.165, 1.385, -0.085)), 0.016, 0.007),
        (Vector((-0.115, 1.305, -0.178)), 0.017, 0.007),
        (Vector((-0.025, 1.210, -0.197)), 0.017, 0.007),
        (Vector((0.060, 1.100, -0.192)), 0.016, 0.007),
        (Vector((0.125, 0.990, -0.145)), 0.015, 0.007),
    ], Vector((0.6, 0.8, 0)), n=6, subdiv=2)], M['strap'])
    add_torso('BandolierBuckle', buckle_shells((-0.052, 1.260, -0.204), 0.028, 0.022, 0.009, 0.004), M['brass'])

    # --- 2. Continuous tailored coat sleeves (posed space, fitted to arms) ---
    sleeves = []
    for sh_n, el_n, wr_n in (
        ((0.145, 1.345, 0.000), (0.285, 1.200, 0.010), (0.425, 1.065, 0.022)),
        ((-0.145, 1.345, 0.000), (-0.285, 1.200, 0.010), (-0.425, 1.065, 0.022)),
    ):
        sh, el, wr = pose(sh_n), pose(el_n), pose(wr_n)
        sleeves.append(path_shell([
            (sh + Vector((0, 0.030, 0)), 0.100, 0.096),
            (sh, 0.094, 0.092),
            (sh.lerp(el, 0.55), 0.084, 0.083),
            (el, 0.077, 0.076),
            (el.lerp(wr, 0.55), 0.070, 0.070),
            (wr, 0.063, 0.064),
        ], Vector((0, 0, 1)), n=8, subdiv=2, pleats=1, pleat_depth=0.06))
    parts.append(make_shells('CoatSleeves', sleeves, M['coatSlate']))
    # Dark leather gloves over the base hands (posed space, wrist -> fingertips)
    glove_shells = []
    for s in (-1, 1):
        wr = pose((s * 0.425, 1.065, 0.022))
        hand = pose((s * 0.475, 1.045, 0.020))
        d = (hand - wr).normalized()
        glove_shells.append(path_shell([
            (wr - d * 0.030, 0.046, 0.044),
            (hand, 0.042, 0.032),
            (hand + d * 0.065, 0.030, 0.018),
        ], Vector((0, 0, 1)), n=8, subdiv=2))
    parts.append(make_shells('LeatherGloves', glove_shells, M['leather']))

    # --- 3. Cinched double belt, brass buckles, hip pouches ------------------
    add_torso('DoubleBelt', [
        torus_shell((0.000, 1.075, -0.038), 0.178, 0.162, 0.016, 16, 5),
        torus_shell((0.000, 1.025, -0.034), 0.176, 0.160, 0.010, 16, 5),
    ], M['strap'])
    add_torso('BeltBuckles',
        buckle_shells((0.000, 1.075, -0.200), 0.038, 0.024, 0.009, 0.004)
        + buckle_shells((0.000, 1.025, -0.194), 0.038, 0.024, 0.009, 0.004),
        M['brass'])
    pouches, rivets = [], []
    for px, py, pz, sx, sy, sz in [
        (-0.172, 1.020, -0.015, 0.026, 0.036, 0.020),
        (0.172, 1.020, -0.015, 0.026, 0.036, 0.020),
        (-0.118, 0.995, -0.118, 0.019, 0.028, 0.016),
    ]:
        pouches.append(box_shell((px, py, pz), (sx, sy, sz), 0.22, 2))
        pouches.append(box_shell((px, py + sy * 0.65, pz - sz * 0.25),
                                 (sx * 0.98, 0.007, sz * 1.05), 0.22, 2))
        rivets.append(ellipsoid_shell((px, py + sy * 0.65, pz - sz * 1.30),
                                      (0.0035, 0.0035, 0.003), None, 6, 4))
    add_torso('HipPouches', pouches, M['leather'])
    add_torso('PouchRivets', rivets, M['brass'])

    # --- 4. Flared split coat skirt + pleated wind-raked cloak drapes --------
    add_torso('CoatSkirt', [
        path_shell([
            (Vector((-0.075, 1.010, -0.065)), 0.030, 0.011),
            (Vector((-0.105, 0.900, -0.080)), 0.042, 0.010),
            (Vector((-0.135, 0.770, -0.095)), 0.054, 0.008),
            (Vector((-0.160, 0.650, -0.105)), 0.060, 0.006),
            (Vector((-0.148, 0.540, -0.098)), 0.042, 0.004),
            (Vector((-0.130, 0.480, -0.084)), 0.012, 0.003),
        ], Vector((1, 0, 0)), n=10, subdiv=2, pleats=2, pleat_depth=0.28),
        path_shell([
            (Vector((0.075, 1.010, -0.065)), 0.030, 0.011),
            (Vector((0.108, 0.895, -0.082)), 0.042, 0.010),
            (Vector((0.140, 0.765, -0.098)), 0.054, 0.008),
            (Vector((0.168, 0.640, -0.108)), 0.058, 0.006),
            (Vector((0.182, 0.535, -0.098)), 0.040, 0.004),
            (Vector((0.195, 0.465, -0.082)), 0.012, 0.003),
        ], Vector((1, 0, 0)), n=10, subdiv=2, pleats=2, pleat_depth=0.28),
        path_shell([
            (Vector((-0.015, 1.010, 0.072)), 0.062, 0.012),
            (Vector((0.015, 0.860, 0.100)), 0.078, 0.010),
            (Vector((0.055, 0.700, 0.135)), 0.094, 0.008),
            (Vector((0.100, 0.540, 0.168)), 0.098, 0.006),
            (Vector((0.145, 0.420, 0.195)), 0.070, 0.004),
            (Vector((0.175, 0.355, 0.210)), 0.018, 0.003),
        ], Vector((1, 0, 0)), n=10, subdiv=2, pleats=3, pleat_depth=0.30),
    ], M['coatDark'])
    add_torso('CloakDrapes', [
        path_shell([
            (Vector((-0.085, 1.370, 0.085)), 0.022, 0.008),
            (Vector((-0.060, 1.180, 0.125)), 0.030, 0.007),
            (Vector((-0.015, 0.980, 0.170)), 0.038, 0.006),
            (Vector((0.035, 0.780, 0.215)), 0.044, 0.005),
            (Vector((0.080, 0.600, 0.250)), 0.032, 0.004),
            (Vector((0.105, 0.485, 0.270)), 0.010, 0.003),
        ], Vector((1, 0, 0)), n=8, subdiv=2, pleats=3, pleat_depth=0.30),
        path_shell([
            (Vector((0.010, 1.370, 0.095)), 0.024, 0.008),
            (Vector((0.045, 1.175, 0.145)), 0.034, 0.007),
            (Vector((0.095, 0.970, 0.198)), 0.042, 0.006),
            (Vector((0.155, 0.770, 0.245)), 0.046, 0.005),
            (Vector((0.205, 0.580, 0.280)), 0.034, 0.004),
            (Vector((0.235, 0.460, 0.298)), 0.010, 0.003),
        ], Vector((1, 0, 0)), n=8, subdiv=2, pleats=3, pleat_depth=0.30),
        path_shell([
            (Vector((0.090, 1.365, 0.092)), 0.020, 0.008),
            (Vector((0.130, 1.175, 0.142)), 0.028, 0.007),
            (Vector((0.180, 0.975, 0.190)), 0.036, 0.006),
            (Vector((0.235, 0.790, 0.235)), 0.038, 0.005),
            (Vector((0.285, 0.640, 0.265)), 0.024, 0.004),
            (Vector((0.310, 0.540, 0.275)), 0.008, 0.003),
        ], Vector((1, 0, 0)), n=8, subdiv=2, pleats=3, pleat_depth=0.30),
    ], M['coatSlate'])

    # --- 5. Dark leggings + tapered thigh-high strapped boots (posed space) --
    for s, tag in ((1, 'R'), (-1, 'L')):
        # Centre-lines taken from the Onizaki leg cross-sections, 2-4 cm outside skin
        hip = pose((s * 0.081, 0.860, -0.029))
        knee = pose((s * 0.072, 0.470, -0.004))
        ankle = pose((s * 0.064, 0.100, 0.024))
        parts.append(make_shells(f'Legging_{tag}', [path_shell([
            (hip, 0.106, 0.108), (hip.lerp(knee, 0.45), 0.092, 0.096),
            (knee, 0.078, 0.086), (knee.lerp(ankle, 0.5), 0.066, 0.074),
            (ankle, 0.056, 0.062),
        ], Vector((1, 0, 0)), n=10, subdiv=2)], M['cloth']))
        boot_top = hip.lerp(knee, 0.16)
        parts.append(make_shells(f'BootUpper_{tag}', [path_shell([
            (boot_top, 0.106, 0.110),
            (boot_top.lerp(knee, 0.50), 0.096, 0.100),
            (knee + Vector((0, 0.014, 0)), 0.082, 0.090),
        ], Vector((1, 0, 0)), n=10, subdiv=2, pleats=1, pleat_depth=0.06)], M['boot']))
        # Tapered shafts: ~15-20% slimmer than the earlier cylindrical boots
        parts.append(make_shells(f'BootShin_{tag}', [path_shell([
            (knee - Vector((0, 0.008, 0)), 0.080, 0.088),
            (knee.lerp(ankle, 0.45), 0.068, 0.076),
            (ankle, 0.058, 0.064),
        ], Vector((1, 0, 0)), n=10, subdiv=2)], M['boot']))
        parts.append(make_shells(f'BootStraps_{tag}', [
            torus_shell(boot_top + Vector((0, 0.005, 0)), 0.104, 0.108, 0.007, 12, 5),
            torus_shell(knee + Vector((0, 0.005, 0)), 0.080, 0.086, 0.007, 12, 5),
            path_shell([
                (boot_top.lerp(knee, 0.35) + Vector((-0.078, 0.005, -0.102)), 0.006, 0.004),
                (boot_top.lerp(knee, 0.35) + Vector((0, 0, -0.112)), 0.006, 0.004),
                (boot_top.lerp(knee, 0.35) + Vector((0.078, -0.005, -0.102)), 0.006, 0.004),
            ], Vector((0, 1, 0)), n=6, subdiv=2),
            path_shell([
                (knee.lerp(ankle, 0.30) + Vector((-0.062, 0, -0.074)), 0.005, 0.004),
                (knee.lerp(ankle, 0.30) + Vector((0, 0, -0.082)), 0.006, 0.004),
                (knee.lerp(ankle, 0.30) + Vector((0.062, 0, -0.074)), 0.005, 0.004),
            ], Vector((0, 1, 0)), n=6, subdiv=2),
        ], M['strap']))
        parts.append(make_shells(f'BootBuckles_{tag}',
            buckle_shells(boot_top.lerp(knee, 0.35) + Vector((0, 0, -0.116)), 0.022, 0.016, 0.007, 0.004)
            + buckle_shells(knee.lerp(ankle, 0.30) + Vector((0, 0, -0.086)), 0.020, 0.014, 0.007, 0.004),
            M['brass']))

    # --- 6. Thin crimson streaming ribbons from the fitted scarf wrap -------
    # Built in posed space (no second pose warp) from the posed neck anchor.
    scarf_root = pose((0.055, 1.400, -0.070))
    # Three overlapping cloth folds hugging the neck over the mara scarf wrap,
    # plus a draped front cross-fold so the wrap reads as layered fabric.
    neck_c = pose((0.000, 1.395, -0.025))
    parts.append(make_shells('ScarfFolds', [
        cloth_band_shell(neck_c, 0.093, 0.088, 0.009, 0.019, 18, 6,
                         tilt=(0.14, 0.03, 0), wave=0.005, phase=0.4),
        cloth_band_shell(neck_c + Vector((0, -0.020, 0)), 0.088, 0.083, 0.008, 0.015,
                         18, 6, tilt=(0.22, -0.04, 0.03), wave=0.004, phase=1.8),
        cloth_band_shell(neck_c + Vector((0.004, 0.013, -0.010)), 0.099, 0.096, 0.010, 0.016,
                         18, 6, tilt=(0.30, -0.06, -0.05), wave=0.006, phase=2.7),
    ], M['scarf']))
    parts.append(make_shells('ScarfCrossFold', [path_shell([
        (neck_c + Vector((-0.088, 0.014, -0.040)), 0.015, 0.006),
        (neck_c + Vector((-0.032, -0.008, -0.094)), 0.019, 0.007),
        (neck_c + Vector((0.044, -0.014, -0.088)), 0.016, 0.006),
        (neck_c + Vector((0.096, 0.006, -0.038)), 0.010, 0.004),
    ], Vector((0, 1, 0)), n=8, subdiv=2)], M['scarfShade']))
    ribbons = []
    for spec in (
        [(0.00, 0.00, 0.00, .011, .0028), (0.09, 0.018, -0.030, .010, .0026),
         (0.19, 0.006, -0.066, .009, .0023), (0.29, -0.016, -0.096, .006, .0018),
         (0.38, -0.004, -0.114, .003, .0012), (0.43, -0.022, -0.122, .001, .0007)],
        [(0.01, -0.016, 0.004, .010, .0026), (0.09, -0.068, -0.030, .010, .0025),
         (0.18, -0.150, -0.070, .008, .0022), (0.27, -0.232, -0.102, .006, .0017),
         (0.34, -0.296, -0.122, .003, .0011), (0.38, -0.328, -0.130, .001, .0007)],
    ):
        ribbons.append(path_shell(
            [(scarf_root + Vector((x, y, z)), w, t) for x, y, z, w, t in spec],
            Vector((0, 1, 0)), n=6, subdiv=3))
    parts.append(make_shells('ScarfStreamers', ribbons, M['scarf']))
    # Fold shade under the lower ribbon
    fold = make_shells('ScarfStreamerFold', [path_shell([
        (scarf_root + Vector((0.02, -0.032, -0.014)), 0.005, 0.0016),
        (scarf_root + Vector((0.14, -0.118, -0.060)), 0.004, 0.0014),
        (scarf_root + Vector((0.26, -0.215, -0.100)), 0.003, 0.0010),
        (scarf_root + Vector((0.36, -0.305, -0.126)), 0.0008, 0.0006),
    ], Vector((0, 1, 0)), n=6, subdiv=3)], M['scarfShade'])
    parts.append(fold)

    # --- 7. Extra wind-swept curved hair locks (layered over mara anime hair) -
    # Built in posed space near the posed head crown, streaming +X (screen left).
    head_crown = pose((0.000, 1.610, -0.020))
    wind_locks = []
    for spec in (
        [(-0.090, 0.020, -0.020, .016, .008), (-0.010, 0.030, -0.050, .015, .008),
         (0.075, 0.005, -0.042, .010, .006), (0.145, -0.045, -0.020, .002, .002)],
        [(-0.080, -0.010, -0.055, .013, .007), (0.000, -0.002, -0.078, .012, .007),
         (0.070, -0.032, -0.062, .008, .005), (0.130, -0.080, -0.038, .002, .002)],
        [(-0.095, -0.030, -0.030, .012, .007), (-0.020, -0.010, -0.060, .011, .006),
         (0.050, -0.040, -0.055, .007, .005), (0.105, -0.095, -0.030, .002, .002)],
        [(0.055, -0.005, -0.040, .012, .007), (0.115, -0.025, -0.015, .010, .006),
         (0.175, -0.070, 0.012, .006, .004), (0.210, -0.115, 0.025, .0015, .002)],
        [(-0.020, 0.035, 0.035, .013, .008), (0.055, 0.025, 0.045, .012, .007),
         (0.120, -0.010, 0.065, .007, .005), (0.165, -0.055, 0.080, .0015, .002)],
    ):
        wind_locks.append(path_shell(
            [(head_crown + Vector((x, y, z)), w, t) for x, y, z, w, t in spec],
            Vector((0, 1, 0)), n=6, subdiv=2))
    parts.append(make_shells('WindHairLocks', wind_locks, M['hair']))
    # Hair cap + diagonal fringe filling the forehead/temples over the Onizaki
    # scalp (the mara fringe is parted to one side; p3 has a full swept fringe).
    head_c = pose((0.000, 1.610, 0.010))
    face_f = pose((0.000, 1.540, -0.122))
    cap_c = pose((0.000, 1.650, 0.012))
    cap_shells = [
        ellipsoid_shell(cap_c, (0.135, 0.105, 0.135), None, 14, 8),
        # Diagonal fringe above the eyes, descending only at the temples
        path_shell([
            (head_c + Vector((0.050, 0.075, -0.045)), 0.020, 0.009),
            (face_f + Vector((0.095, 0.095, 0.005)), 0.018, 0.008),
            (face_f + Vector((0.020, 0.080, -0.012)), 0.014, 0.006),
            (face_f + Vector((-0.055, 0.065, 0.004)), 0.008, 0.005),
            (face_f + Vector((-0.095, 0.040, 0.020)), 0.0015, 0.002),
        ], Vector((0, 1, 0)), n=8, subdiv=2),
        path_shell([
            (head_c + Vector((0.065, 0.065, -0.035)), 0.016, 0.008),
            (face_f + Vector((0.115, 0.060, 0.010)), 0.014, 0.007),
            (face_f + Vector((0.095, -0.015, 0.025)), 0.009, 0.005),
            (face_f + Vector((0.070, -0.070, 0.040)), 0.0015, 0.002),
        ], Vector((1, 0, 0)), n=8, subdiv=2),
        path_shell([
            (head_c + Vector((-0.065, 0.070, -0.030)), 0.017, 0.008),
            (face_f + Vector((-0.100, 0.075, 0.005)), 0.015, 0.007),
            (face_f + Vector((-0.120, -0.015, 0.020)), 0.009, 0.005),
            (face_f + Vector((-0.105, -0.070, 0.035)), 0.0015, 0.002),
        ], Vector((1, 0, 0)), n=8, subdiv=2),
        # Central forehead lock closing the part gap above the brows
        path_shell([
            (head_c + Vector((-0.010, 0.090, -0.060)), 0.022, 0.009),
            (face_f + Vector((0.025, 0.080, -0.010)), 0.018, 0.007),
            (face_f + Vector((-0.015, 0.070, 0.000)), 0.012, 0.006),
            (face_f + Vector((-0.050, 0.055, 0.012)), 0.0015, 0.002),
        ], Vector((0, 1, 0)), n=8, subdiv=2),
    ]
    parts.append(make_shells('HairFringeCap', cap_shells, M['hair']))

    # --- 8. Thin dark iron sword with brass crossguard (posed space) ---------
    parts.append(make_shells('SwordGrip', [path_shell([
        (pommel_c, 0.010, 0.010), (sword_hand, 0.012, 0.012), (guard_c, 0.011, 0.011)
    ], sword_width, n=8, subdiv=2)], M['leather']))
    parts.append(make_shells('SwordFittings', [
        ellipsoid_shell(pommel_c, (0.016, 0.016, 0.016), None, 8, 5),
        path_shell([(guard_c - sword_dir * 0.014, 0.015, 0.015),
                    (guard_c - sword_dir * 0.004, 0.017, 0.017)], sword_width, n=8, subdiv=2),
    ], M['brass']))
    parts.append(make_shells('SwordCrossguard', [path_shell([
        (guard_c - sword_width * 0.090 - sword_dir * 0.020, 0.005, 0.009),
        (guard_c - sword_width * 0.050, 0.009, 0.012),
        (guard_c, 0.012, 0.015),
        (guard_c + sword_width * 0.050, 0.009, 0.012),
        (guard_c + sword_width * 0.090 - sword_dir * 0.020, 0.005, 0.009),
    ], sword_dir, n=8, subdiv=2)], M['brass']))
    parts.append(make_shells('SwordBlade', [path_shell([
        (guard_c, 0.018, 0.0045),
        (guard_c.lerp(tip_c, 0.25), 0.016, 0.0040),
        (guard_c.lerp(tip_c, 0.60), 0.010, 0.0028),
        (guard_c.lerp(tip_c, 0.88), 0.005, 0.0018),
        (tip_c, 0.0010, 0.0008),
    ], sword_width, n=6, subdiv=2)], M['iron']))
    parts.append(make_shells('SwordEdge', [path_shell([
        (guard_c + sword_width * 0.015, 0.0018, 0.0014),
        (guard_c.lerp(tip_c, 0.45) + sword_width * 0.011, 0.0015, 0.0012),
        (guard_c.lerp(tip_c, 0.85) + sword_width * 0.004, 0.0010, 0.0008),
    ], sword_width, n=6, subdiv=2)], M['steel']))

    # --- 9. Deterministic micro-variation + sole/height normalisation -------
    hair_obj = next(o for o in parts if o.name == 'WindHairLocks')
    for v in hair_obj.data.vertices:
        v.co += Vector(((rng.random() - 0.5) * 0.0005,
                        (rng.random() - 0.5) * 0.0004,
                        (rng.random() - 0.5) * 0.0005))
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

    # --- 10. Moody slate-blue studio rig + 4-view Cycles CPU previews -------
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
        ('MoonKey', Vector((2.0, 2.2, -2.4)), (0.68, 0.80, 1.00), 270.0, 1.8),
        ('MoonFill', Vector((-1.5, 1.2, -2.6)), (0.55, 0.68, 0.88), 80.0, 2.6),
        ('FireRim', Vector((-1.9, 1.7, 1.9)), (1.00, 0.54, 0.26), 290.0, 1.2),
        ('FaceSoft', Vector((0.3, 1.7, -2.5)), (0.82, 0.86, 0.96), 25.0, 1.6),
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

    # --- 11. Exports (glTF coordinates preserved: export_yup=False) ---------
    glb_path = out / 'heroine.glb'
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path), export_format='GLB', use_selection=False,
        export_apply=True, export_yup=False, export_materials='EXPORT',
        export_normals=True, export_texcoords=True, export_image_format='AUTO',
        export_lights=False, export_cameras=False, export_extras=True,
    )
    blend_path = out / 'heroine.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)

    manifest = {
        'asset': 'heroine',
        'generator': 'hmphdev/after-ash-studio art/heroine.py',
        'blender_version': bpy.app.version_string,
        'seed': SEED,
        'quality': quality,
        'base': {
            'name': 'Genshin Style Anime Female Base Mesh For Blender',
            'author': 'David Onizaki (@donizaki)',
            'license': 'CC BY 4.0',
            'url': 'https://sketchfab.com/3d-models/genshin-style-anime-female-base-mesh-for-blender-c2d6727e8c9742feb9a4a3bccac6e0e0',
            'attribution': 'assets/onizaki/THIRD_PARTY.md',
            'adaptation': 'Z-flip with reversed winding, uniform scale, procedural contrapposto warp, iris darkening, palette recolours',
        },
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
            'pose': 'procedural contrapposto warp applied to base, wardrobe and coat',
            'screen_left': '+X (scarf tails and hair stream +X)',
            'screen_right': '-X (sword in -X hand, ~35 deg down-right)',
            'gltf_export_yup': False,
        },
        'files': {
            'glb': glb_path.name, 'blend': blend_path.name,
            'manifest': 'heroine_manifest.json', 'views': view_files,
            'dark_face_texture': face_png.name,
        },
    }
    (out / 'heroine_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'HEROINE OK: {len(parts)} parts, {tri_count} tris, {len(materials_used)} materials, '
          f'height {bmax.y - bmin.y:.4f} m, sole {bmin.y:.5f}', flush=True)
    return manifest
