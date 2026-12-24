import mujoco
import numpy as np
import pytest

from armcam.arm import facing, load, load_arm, model_angles, points, sagged, UnknownConvention
from armcam.models import model_xml
from helpers import mujoco_points, random_logs

ARM = load_arm("so100")
LOG = random_logs(5, seed=7)


def test_home_pose_is_the_models_home_pose():
    got = model_angles(ARM, [[0, 90, 90, 90, 90, 0]])[0, :5]
    assert np.allclose(np.degrees(got), [0, -90, 90, 90, -90])


def test_same_points_as_mujoco():
    log = random_logs(50, seed=0)
    assert np.abs(points(ARM, log) - mujoco_points("so100", log)).max() < 1e-6


def test_so101_points_match_mujoco_too():
    log = random_logs(50, seed=0)
    got = points(load_arm("so101"), log, convention="lerobot-new")
    assert np.abs(got - mujoco_points("so101", log)).max() < 1e-5


def test_both_arms_strike_the_same_pose_from_the_same_older_log():
    # the two arms are nearly the same size; the SO-100 points along -y, the SO-101 along +x
    log = random_logs(50, seed=2)
    a, b = points(ARM, log), points(load_arm("so101"), log)
    a = np.stack([-a[..., 1], a[..., 0], a[..., 2]], -1)
    a, b = a - a[:, :1], b - b[:, :1]
    joints = [2, 4, 6, 7]                                       # elbow, wrist, roll, tip
    assert np.linalg.norm(a - b, axis=-1)[:, joints].max() < 0.02


def test_joint_points_lie_on_the_round_faces():
    # shoot a ray along each joint's axis onto the model's own mesh, 3 mm beside the center screw's hole
    for name, convention in (("so100", "lerobot-old"), ("so101", "lerobot-new")):
        arm, zero = load_arm(name), np.zeros((1, 6))
        m = mujoco.MjModel.from_xml_path(str(model_xml(name)))
        d = mujoco.MjData(m)
        d.qpos[:] = model_angles(arm, zero, convention=convention)[0]
        mujoco.mj_forward(m, d)
        X = points(arm, zero, convention=convention)[0]
        for j in range(3):
            out = (X[2 * j] - X[2 * j + 1]) / np.linalg.norm(X[2 * j] - X[2 * j + 1])
            beside = np.cross(out, [0.3, 0.5, 0.8])
            beside *= 0.003 / np.linalg.norm(beside)
            for p, away in ((X[2 * j], out), (X[2 * j + 1], -out)):
                hit = mujoco.mj_ray(m, d, p + beside + 0.2 * away, -away, np.array([0, 0, 1, 0, 0, 0], np.uint8),
                                    1, -1, np.zeros(1, np.int32))
                assert abs(hit - 0.2) < 0.002, (name, j)       # the SO-101's elbow face is slightly slanted


def test_the_arms_weight_pulls_on_its_joints_as_in_mujoco():
    import mujoco
    for name, convention in (("so100", "lerobot-old"), ("so101", "lerobot-new")):
        m = mujoco.MjModel.from_xml_path(str(model_xml(name)))
        d, log, arm = mujoco.MjData(m), random_logs(30, 5), load_arm(name)
        ours = load(arm, log, convention)
        for q, mine in zip(model_angles(arm, log, convention=convention), ours):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            assert np.allclose(mine, -d.qfrc_bias[:5], atol=1e-6)
        assert np.abs(ours).max() > .3


def test_an_arm_that_gives_hangs_lower():
    log = np.array([[0, 90, 90, 0, 0, 0.]])
    stiff, soft = (points(ARM, sagged(ARM, log, give))[0] for give in (0, 5))
    assert soft[7, 2] < stiff[7, 2] - .005 and np.allclose(soft[10:], stiff[10:])


def test_elbow_error_moves_only_what_is_past_the_elbow():
    a, b = points(ARM, LOG), points(ARM, LOG, zeros_deg=[0, 0, 5, 0, 0])
    still = [0, 1, 2, 3, 10, 11]
    assert np.allclose(a[:, still], b[:, still]) and not np.allclose(a[:, 4], b[:, 4])


def test_a_zero_error_is_subtracted_from_the_log():
    shifted = LOG + [4, -3, 6, 2, -5, 0]
    assert np.allclose(points(ARM, shifted, zeros_deg=[4, -3, 6, 2, -5]), points(ARM, LOG))


def test_base_points_never_move():
    assert np.ptp(points(ARM, random_logs(20, seed=1))[:, 10:], axis=0).max() == 0


def test_the_nearer_face_is_the_one_facing_the_camera():
    # arm pointing straight ahead (pan 0): its left faces (+x) look toward +x
    log = [[0, 90, 90, 0, 0, 0]]
    assert (facing(ARM, log, [1, 0, 0.1]) == [[0, 0, 0]]).all()
    assert (facing(ARM, log, [-1, 0, 0.1]) == [[1, 1, 1]]).all()


def test_unknown_convention_is_refused():
    with pytest.raises(UnknownConvention):
        points(ARM, LOG, convention="guess")
