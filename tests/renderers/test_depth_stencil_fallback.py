"""Renderers with both depth and stencil, with and without the
'depth32float-stencil8' feature.

Without the feature, such a renderer uses a 'depth24plus-stencil8' depth
buffer: the image must be the same as with the feature. The device is global
to a process, so each case renders in a subprocess of its own.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from ..testutils import can_use_wgpu_lib


if not can_use_wgpu_lib:
    pytest.skip("Skipping tests that need the wgpu lib", allow_module_level=True)


# The subprocesses import this module as tests.renderers.test_depth_stencil_fallback
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


def _stencil_scene(gfx, wgpu, la):
    """A scene that needs both the depth and the stencil test."""
    scene = gfx.Scene()
    # Writes 1 to the stencil in a square, without color or depth
    write_1 = wgpu.StencilFaceState(compare="always", pass_op="replace")
    mask = gfx.Mesh(
        gfx.plane_geometry(1.2, 1.2),
        gfx.MeshBasicMaterial(
            color_write=False,
            depth_write=False,
            stencil_value=1,
            stencil_front_state=write_1,
            stencil_back_state=write_1,
        ),
    )
    scene.add(mask)
    # Two crossing planes, drawn only where the stencil is 1: which one is in
    # front changes along x, so the depth test decides too.
    equal = wgpu.StencilFaceState(compare="equal")
    for color, rotation in [("#f00", 0.4), ("#0f0", -0.4)]:
        plane = gfx.Mesh(
            gfx.plane_geometry(2, 2),
            gfx.MeshBasicMaterial(
                color=color,
                side="both",
                stencil_value=1,
                stencil_front_state=equal,
                stencil_back_state=equal,
            ),
        )
        plane.local.rotation = la.quat_from_euler((0, rotation, 0))
        plane.render_order = 1
        scene.add(plane)
    return scene


def render(with_feature):
    """Render the cases; return ({name: rgba array}, depth-stencil format, has_feature)."""
    import wgpu
    import pygfx as gfx
    import pylinalg as la
    from pygfx.renderers.wgpu.engine.effectpasses import FogPass

    if not with_feature:
        gfx.renderers.wgpu.enable_wgpu_features("!depth32float-stencil8")

    camera = gfx.PerspectiveCamera(50)
    camera.local.z = 3

    def render_one(scene, enable_stencil, effect_passes=()):
        target = gfx.Texture(dim=2, size=(64, 64, 1), format="rgba8unorm")
        renderer = gfx.WgpuRenderer(
            target, pixel_scale=1, ppaa="none", enable_stencil=enable_stencil
        )
        renderer.effect_passes = list(effect_passes)
        renderer.render(scene, camera)
        return renderer, renderer.snapshot()

    images = {}
    renderer, images["stencil"] = render_one(_stencil_scene(gfx, wgpu, la), True)
    fmt = renderer._blender._texture_info["depth_stencil"]["format"]

    # An effect pass that reads the depth: the same with and without stencil
    box = gfx.Scene()
    box.add(gfx.Mesh(gfx.box_geometry(1, 1, 1), gfx.MeshBasicMaterial(color="#f00")))
    box.children[0].local.rotation = la.quat_from_euler((0.6, 0.6, 0))
    fog = FogPass(color="#000", power=0.5)
    _, images["fog_stencil"] = render_one(box, True, [fog])
    _, images["fog_no_stencil"] = render_one(box, False, [fog])

    has_feature = "depth32float-stencil8" in renderer.device.features
    return images, fmt, has_feature


def _render_in_subprocess(with_feature):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.npz")
        code = f"""
import numpy as np
from tests.renderers.test_depth_stencil_fallback import render
images, fmt, has_feature = render({with_feature!r})
np.savez({out!r}, fmt=fmt, has_feature=has_feature, **images)
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=180,
            cwd=REPO_ROOT,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        with np.load(out) as f:
            images = {k: f[k] for k in f.files}
    fmt, has_feature = str(images.pop("fmt")), bool(images.pop("has_feature"))
    return images, fmt, has_feature


@pytest.fixture(scope="module")
def renders():
    with_feature, fmt_with, has_feature = _render_in_subprocess(True)
    without, fmt_without, has_feature_without = _render_in_subprocess(False)
    assert not has_feature_without
    assert fmt_without == "depth24plus-stencil8"
    if has_feature:
        assert fmt_with == "depth32float-stencil8"
    return {"with": with_feature if has_feature else None, "without": without}


def _diff(a, b):
    return np.abs(a.astype(int) - b.astype(int)).max(axis=-1)


def test_depth_stencil_without_feature_matches(renders):
    if renders["with"] is None:
        pytest.skip("The adapter has no depth32float-stencil8 to compare with")
    im_with, im_without = renders["with"]["stencil"], renders["without"]["stencil"]
    # The stencil and the depth test both show: red and green, and black
    # outside the square
    for im in (im_with, im_without):
        assert im[32, :, 0].max() > 200 and im[32, :, 1].max() > 200
        assert im[2, 2, :3].max() == 0 and im[32, 32, :3].max() > 0
    diff = _diff(im_with, im_without)
    # Where the planes cross, 24 bits of depth may pick the other plane
    assert (diff > 0).mean() < 0.01, f"{(diff > 0).mean():.1%} differ"


@pytest.mark.parametrize("case", ["with", "without"])
def test_depth_effect_pass_with_stencil(renders, case):
    # An effect pass that reads the depth binds only its depth aspect
    if renders[case] is None:
        pytest.skip("The adapter has no depth32float-stencil8")
    images = renders[case]
    fogged = images["fog_no_stencil"][..., :3]
    assert 0 < fogged.max() < 255  # the fog darkens the box
    assert _diff(images["fog_stencil"], images["fog_no_stencil"]).max() == 0
