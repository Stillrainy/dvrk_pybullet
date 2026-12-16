# SPDX-License-Identifier: MIT
"""Exercise optical geometry independent of the ROS frontend."""
import numpy as np
import pytest

from dvrk_simulator_base.types import Pose
from dvrk_pybullet.camera import CameraOptions
from dvrk_pybullet.gl_camera import ModernGLCamera, projection


def test_projection_uses_horizontal_fov_and_optical_axes():
    options = CameraOptions(width=320, height=240, horizontal_fov_degrees=90)
    clip = projection(options)
    for distance, expected_depth in [(options.near_m, -1), (options.far_m, 1)]:
        p = clip @ np.array([distance, -0.75 * distance, distance, 1])
        np.testing.assert_allclose(p[:3] / p[3], [1, -1, expected_depth], atol=1e-6)


@pytest.mark.parametrize("mode, shadows", [("mono", False), ("stereo", True)])
def test_camera_updates_pose_and_preserves_rectified_disparity(mode, shadows):
    p = pytest.importorskip("pybullet")
    pytest.importorskip("moderngl")
    pytest.importorskip("trimesh")
    options = CameraOptions(
        mode=mode, renderer="moderngl", width=320, height=240, horizontal_fov_degrees=90,
        baseline_m=0.02, light_enabled=shadows,
    )
    client = p.connect(p.DIRECT)
    camera = None
    try:
        camera = ModernGLCamera(p, client, options)
        shape = p.createVisualShape(
            p.GEOM_BOX, halfExtents=(0.025, 0.025, 0.001), rgbaColor=(1, 0, 0, 1),
            physicsClientId=client,
        )
        body = p.createMultiBody(
            baseVisualShapeIndex=shape, basePosition=[0, -0.05, 0.4],
            baseInertialFramePosition=[0.03, 0, 0], physicsClientId=client,
        )
        optical = Pose(np.zeros(3), np.eye(3))

        def centers():
            frame = camera.capture(optical, 0)
            assert frame.rgba.shape == (240, options.transport_width, 4)
            for eye in np.hsplit(frame.rgba, options.transport_width // options.width):
                y, x = np.nonzero(eye[:, :, 1] < 50)
                yield (x.mean() + 0.5, y.mean() + 0.5)

        # 160 px focal length, 20 mm baseline at 400 mm depth => 8 px disparity.
        expected = [[164, 100], [156, 100]] if mode == "stereo" else [[160, 100]]
        np.testing.assert_allclose(list(centers()), expected, atol=0.6)
        p.resetBasePositionAndOrientation(
            body, [0.08, 0, 0.4], [0, 0, 0, 1], physicsClientId=client
        )
        np.testing.assert_allclose(list(centers()), np.array(expected) + 20, atol=0.6)
        p.removeBody(body, physicsClientId=client)
        assert camera.capture(optical, 0).rgba[:, :, 1].min() > 200
    finally:
        if camera is not None:
            camera.close()
        p.disconnect(client)
