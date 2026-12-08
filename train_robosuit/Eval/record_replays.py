"""
Render an eval's replayed episodes to one mp4 — in a process of its own.
========================================================================
The eval scripts collect the replayed trajectories and hand them here as an
.npz; nothing in this file knows about policies or tasks.

Why a separate process: the eval already holds an OpenGL context — the passive
viewer's, on its own thread. An offscreen context opened alongside it shares
libmujoco's GL function table, and on a machine with two GPUs (an AMD iGPU
driving the display, an NVIDIA dGPU) the two can land on different drivers.
Whichever initialises first wins, so from run to run the textured geoms — the
table, the walls — render black while untextured ones look fine. A process
with a single context cannot mix them.

Usage (the eval scripts call this; it is not meant to be run by hand):
    python record_replays.py replays.npz out.mp4 [--gif]

--gif also writes out.gif beside the mp4: every episode, at half the frame rate
and 400 px wide, so it plays inline on GitHub.
"""
import os
import sys

# Offscreen, no window — MUST precede `import mujoco`. Anything already set in
# the shell wins.
os.environ.setdefault("MUJOCO_GL", "egl")

import shutil
import subprocess

import numpy as np
import mujoco


#: Used when no viewer camera was handed over (a headless or multi-task eval).
#: MuJoCo's default free camera frames the whole room and leaves the arm a few
#: pixels tall; every scene shares the same arena with the table at the
#: origin, so one side-on framing of the arm and table serves all of them.
WORKSPACE_CAM = dict(lookat=(-0.15, 0.0, 1.0), distance=2.1,
                     azimuth=135.0, elevation=-25.0)


def make_camera(model, p):
    """9 floats from the eval → MjvCamera; NaN = the workspace camera."""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    if np.isnan(p).any():
        cam.lookat[:] = WORKSPACE_CAM['lookat']
        cam.distance = WORKSPACE_CAM['distance']
        cam.azimuth = WORKSPACE_CAM['azimuth']
        cam.elevation = WORKSPACE_CAM['elevation']
    else:
        cam.type, cam.fixedcamid, cam.trackbodyid = int(p[0]), int(p[1]), int(p[2])
        cam.lookat[:] = p[3:6]
        cam.distance, cam.azimuth, cam.elevation = p[6], p[7], p[8]
    return cam


def render(npz_path, out_path, width=640, height=480, border=6, hold=1.0):
    """One frame per control step at real-time fps; each episode framed
    green/red by its terminal-segment criterion and ending on a hold."""
    z = np.load(npz_path)
    model = mujoco.MjModel.from_xml_path(str(z['xml']))
    if 'marker' in z:                         # the goal site, made visible
        sid = int(z['marker'][0])
        model.site_size[sid, 0] = z['marker'][1]
        model.site_rgba[sid] = z['marker'][2:6]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, int(z['key_id']))
    mujoco.mj_forward(model, data)

    # The XML's offscreen buffer bounds the frame; libx264 wants even sizes.
    g = model.vis.global_
    w, h = min(width, g.offwidth) & ~1, min(height, g.offheight) & ~1
    renderer = mujoco.Renderer(model, h, w)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = False                  # hide collision geoms
    opt.geomgroup[1] = True                   # show visual geoms

    fps = float(z['fps'])
    proc = subprocess.Popen(
        [shutil.which('ffmpeg'), '-y', '-loglevel', 'error',
         '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
         '-r', f'{fps:g}', '-i', '-', '-an',
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', out_path],
        stdin=subprocess.PIPE)

    n_done = 0
    try:
        for qpos, mocap, ok, p in zip(z['qpos'], z['mocap'], z['ok'], z['cam']):
            if model.nmocap:
                data.mocap_pos[:] = mocap
            cam = make_camera(model, p)
            color = (40, 200, 40) if ok else (220, 40, 40)
            for q in qpos:
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam, scene_option=opt)
                f = renderer.render()
                for s in (np.s_[:border], np.s_[-border:],
                          np.s_[:, :border], np.s_[:, -border:]):
                    f[s] = color
                proc.stdin.write(f.tobytes())
            for _ in range(int(round(hold * fps))):
                proc.stdin.write(f.tobytes())
            n_done += 1
        proc.stdin.close()
    except BrokenPipeError:
        print(f"! ffmpeg stopped accepting frames for {out_path}")
    rc = proc.wait()
    renderer.close()

    if rc == 0:
        print(f"    ✓ recorded {n_done} episodes → {out_path}")
    else:
        print(f"! ffmpeg exited with {rc}; {out_path} may be incomplete")
    return rc


def to_gif(mp4_path, width=400, fps=12.5):
    """mp4 → gif beside it, with one palette computed over the whole clip."""
    gif_path = os.path.splitext(mp4_path)[0] + ".gif"
    rc = subprocess.run(
        [shutil.which('ffmpeg'), '-nostdin', '-y', '-loglevel', 'error',
         '-i', mp4_path,
         '-vf', f'fps={fps},scale={width}:-1:flags=lanczos,split[a][b];'
                '[a]palettegen=stats_mode=diff[p];'
                '[b][p]paletteuse=dither=bayer:bayer_scale=4',
         '-loop', '0', gif_path]).returncode
    if rc == 0:
        print(f"    ✓ gif → {gif_path} "
              f"({os.path.getsize(gif_path) / 1e6:.1f} MB)")
    else:
        print(f"! ffmpeg exited with {rc} writing {gif_path}")
    return rc


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != '--gif']
    if len(argv) != 2:
        raise SystemExit(__doc__)
    rc = render(argv[0], argv[1])
    if rc == 0 and '--gif' in sys.argv[1:]:
        rc = to_gif(argv[1])
    sys.exit(rc)
