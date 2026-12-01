import struct
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / 'docs' / 'assets'
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def load_stl(filepath):
    with open(filepath, 'rb') as f:
        f.read(80)
        n = struct.unpack('<I', f.read(4))[0]
        data = np.frombuffer(f.read(n * 50), dtype=np.dtype([
            ('normal', '<f4', (3,)),
            ('v', '<f4', (3, 3)),
            ('attr', '<u2')
        ]))
    return data['v'], data['normal']

def shade_triangles(verts, normals, base_color, light_dir=(0.5, 0.7, 1.0)):
    l = np.array(light_dir)
    l = l / np.linalg.norm(l)

    lens = np.linalg.norm(normals, axis=1)
    zero_mask = lens < 1e-4
    if np.any(zero_mask):
        v0, v1, v2 = verts[zero_mask, 0], verts[zero_mask, 1], verts[zero_mask, 2]
        computed = np.cross(v1 - v0, v2 - v0)
        c_lens = np.linalg.norm(computed, axis=1, keepdims=True)
        c_lens[c_lens == 0] = 1.0
        normals[zero_mask] = computed / c_lens
        lens = np.linalg.norm(normals, axis=1)

    norm_n = normals / np.maximum(lens[:, None], 1e-7)

    key_intensity = np.clip(np.sum(norm_n * l, axis=1), 0, 1)
    fill_l = np.array([-0.6, -0.4, 0.5])
    fill_l = fill_l / np.linalg.norm(fill_l)
    fill_intensity = np.clip(np.sum(norm_n * fill_l, axis=1), 0, 1) * 0.35

    ambient = 0.25
    intensity = np.clip(ambient + key_intensity * 0.65 + fill_intensity, 0, 1)

    base = np.array(base_color, dtype=float)
    colors = intensity[:, None] * base[None, :]
    return np.clip(colors, 0, 1)

def plot_mesh(ax, verts, normals, color, title, elev=28, azim=-50, zoom=1.0):
    colors = shade_triangles(verts, normals, color)
    poly = Poly3DCollection(verts, facecolors=colors, edgecolors='none', linewidths=0, alpha=1.0, antialiased=True)
    ax.add_collection3d(poly)

    all_v = verts.reshape(-1, 3)
    mins = all_v.min(axis=0)
    maxs = all_v.max(axis=0)
    center = (mins + maxs) / 2
    max_range = (maxs - mins).max() / 2 * zoom

    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)

    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, color='#f0f4f8', fontsize=12, pad=6, fontweight='bold', family='sans-serif')

def main():
    fig = plt.figure(figsize=(15, 10), facecolor='#131822')

    ax1 = fig.add_subplot(2, 2, 1, projection='3d', facecolor='#131822')
    ax2 = fig.add_subplot(2, 2, 2, projection='3d', facecolor='#131822')
    ax3 = fig.add_subplot(2, 2, 3, projection='3d', facecolor='#131822')
    ax4 = fig.add_subplot(2, 2, 4, projection='3d', facecolor='#131822')

    top_v, top_n = load_stl(ROOT / 'hardware/enclosure/models/top-shell.stl')
    bot_v, bot_n = load_stl(ROOT / 'hardware/enclosure/models/bottom-shell.stl')
    dock_v, dock_n = load_stl(ROOT / 'hardware/enclosure/models/dock-cradle.stl')

    # 1. Assembled Pebble (Closed Shell): Dome view showing curved top and smooth flanks
    # Top shell is at Z >= 0, Bottom shell is below it
    bot_assembled = bot_v.copy()
    bot_assembled[:, :, 2] = -bot_assembled[:, :, 2] # flip to hang below parting plane
    bot_assembled_n = bot_n.copy()
    bot_assembled_n[:, 2] = -bot_assembled_n[:, 2]

    # Plot assembled pebble on ax1
    cols_top = shade_triangles(top_v, top_n, (0.35, 0.58, 0.82))
    cols_bot = shade_triangles(bot_assembled, bot_assembled_n, (0.28, 0.65, 0.62))
    ax1.add_collection3d(Poly3DCollection(top_v, facecolors=cols_top, edgecolors='none', alpha=1.0))
    ax1.add_collection3d(Poly3DCollection(bot_assembled, facecolors=cols_bot, edgecolors='none', alpha=1.0))
    all_pebble = np.vstack([top_v.reshape(-1, 3), bot_assembled.reshape(-1, 3)])
    c = (all_pebble.min(axis=0) + all_pebble.max(axis=0)) / 2
    r = (all_pebble.max(axis=0) - all_pebble.min(axis=0)).max() / 2 * 1.05
    ax1.set_xlim(c[0] - r, c[0] + r); ax1.set_ylim(c[1] - r, c[1] + r); ax1.set_zlim(c[2] - r, c[2] + r)
    ax1.view_init(elev=26, azim=-55)
    ax1.set_axis_off()
    ax1.set_title("Closed Pebble · Domed Crown & OLED Window", color='#f0f4f8', fontsize=12, pad=6, fontweight='bold', family='sans-serif')

    # 2. Bottom View of Assembled Pebble: Underside curvature & magnetic seat
    ax2.add_collection3d(Poly3DCollection(top_v, facecolors=cols_top, edgecolors='none', alpha=1.0))
    ax2.add_collection3d(Poly3DCollection(bot_assembled, facecolors=cols_bot, edgecolors='none', alpha=1.0))
    ax2.set_xlim(c[0] - r, c[0] + r); ax2.set_ylim(c[1] - r, c[1] + r); ax2.set_zlim(c[2] - r, c[2] + r)
    ax2.view_init(elev=-35, azim=-125)
    ax2.set_axis_off()
    ax2.set_title("Underside Contour · Rounded Flanks & Docking Seat", color='#f0f4f8', fontsize=12, pad=6, fontweight='bold', family='sans-serif')

    # 3. Dock Cradle Alone
    plot_mesh(ax3, dock_v, dock_n, (0.45, 0.48, 0.55), "Magnetic Dock · Curved Contour Cradle", elev=32, azim=-45)

    # 4. Exploded Assembly Stack
    d_v = dock_v.copy()
    d_v[:, :, 2] -= 22.0
    d_cols = shade_triangles(d_v, dock_n, (0.42, 0.45, 0.52))

    b_v = bot_assembled.copy()
    b_cols = shade_triangles(b_v, bot_assembled_n, (0.28, 0.65, 0.62))

    t_v = top_v.copy()
    t_v[:, :, 2] += 20.0
    t_cols = shade_triangles(t_v, top_n, (0.35, 0.58, 0.82))

    ax4.add_collection3d(Poly3DCollection(d_v, facecolors=d_cols, edgecolors='none', alpha=0.9))
    ax4.add_collection3d(Poly3DCollection(b_v, facecolors=b_cols, edgecolors='none', alpha=0.95))
    ax4.add_collection3d(Poly3DCollection(t_v, facecolors=t_cols, edgecolors='none', alpha=0.95))

    all_exp = np.vstack([d_v.reshape(-1, 3), b_v.reshape(-1, 3), t_v.reshape(-1, 3)])
    c_exp = (all_exp.min(axis=0) + all_exp.max(axis=0)) / 2
    r_exp = (all_exp.max(axis=0) - all_exp.min(axis=0)).max() / 2 * 1.05
    ax4.set_xlim(c_exp[0] - r_exp, c_exp[0] + r_exp)
    ax4.set_ylim(c_exp[1] - r_exp, c_exp[1] + r_exp)
    ax4.set_zlim(c_exp[2] - r_exp, c_exp[2] + r_exp)
    ax4.view_init(elev=22, azim=-40)
    ax4.set_axis_off()
    ax4.set_title("Exploded Stack · Dock / Rounded Base / Domed Top", color='#f0f4f8', fontsize=12, pad=6, fontweight='bold', family='sans-serif')

    plt.suptitle("Pebble A0 · Double-Curved Pebble Loft (3D CAD Render)", color='#ffffff', fontsize=16, y=0.96, fontweight='bold', family='sans-serif')
    plt.figtext(0.5, 0.02, "usepebble / hardware/enclosure/models · 70.02 × 60.21 × 23.00 mm (Lofted Dual-Curvature Shell)",
                ha='center', color='#8a99ad', fontsize=10, family='sans-serif')

    plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.94])
    output = ASSET_DIR / 'pebble-a0-loft-render.png'
    plt.savefig(output, dpi=200, facecolor=fig.get_facecolor(), edgecolor='none')
    print(f"Render finished: {output}")

if __name__ == '__main__':
    main()
