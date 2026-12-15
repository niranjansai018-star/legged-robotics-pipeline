import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
from so3 import (is_so3, rot_x, rot_y, rot_z, vec_to_so3, so3_to_vec, matrix_exp3, matrix_log3)
def test_so3_suite():
    # 1. Skew-symmetric round-trip & cross product identity: [a]b == a  x b
    a = np.array([1.2, -0.5, 2.3])
    b = np.array([-0.4, 1.7, 0.8])
    assert np.allclose(so3_to_vec(vec_to_so3(a)), a)
    assert np.allclose(vec_to_so3(a) @ b, np.cross(a, b))

    # 2. random axis-angle stress test vs Pinocchio & SciPy (100 random rotations)
    rng = np.random.default_rng(42)
    for _ in range(100):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        theta = rng.uniform(0.0, np.pi - 1e-3)
        rotvec = axis * theta

        R = matrix_exp3(rotvec)
        assert is_so3(R), "Output matrix is not in SO(3)!"
        assert np.allclose(R, pin.exp3(rotvec), atol=1e-7)
        assert np.allclose(R, Rotation.from_rotvec(rotvec).as_matrix(), atol=1e-7)

        log_vec = matrix_log3(R)
        assert np.allclose(matrix_exp3(log_vec), R, atol=1e-7)
        assert np.allclose(log_vec, pin.log3(R), atol=1e-6)

    # 3. Edge Cases: theta = 0 and theta = pi (all 3 principal axes + diagonal axis)
    assert np.allclose(matrix_log3(np.eye(3)), np.zeros(3), atol=1e-8)

    pi_cases = [
        rot_x(np.pi),
        rot_y(np.pi),
        rot_z(np.pi),
        matrix_exp3(np.array([1.0, 1.0, 1.0]) / np.sqrt(3) * np.pi),
    ]    
    for R_pi in pi_cases:
        assert is_so3(R_pi)
        w = matrix_log3(R_pi)
        assert np.isclose(np.linalg.norm(w), np.pi, atol=1e-6)
        assert np.allclose(matrix_exp3(w), R_pi, atol=1e-6)

    # 4. Non-commutativity check: Rx(90) @ Ry(90) != Ry(90) @ Rx(90)
    assert not np.allclose(rot_x(np.pi/2) @ rot_y(np.pi/2), rot_y(np.pi/2) @ rot_x(np.pi/2))

    print("ALL SO(3) UNIT TESTS PASSED!")

def plot_rotated_frame(R, title="Rotated Frame {b} vs Space Frame {s}"):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    origin = np.zeros(3)
    colors = ["r", "g", "b"]
    labels = ["x", "y", "z"]

    for i in range(3):
        # Space frame {s} (dashes)
        e_i = np.eye(3)[:, i]
        ax.quiver(*origin, *e_i, color=colors[i], linestyle="--", alpha=0.4)
        # Body Frame {b} (solid columns of R)
        r_i = R[:, i]
        ax.quiver(*origin, *r_i, color=colors[i], linewidth=2.5, label=f"b_{labels[i]}")    

    ax.set_xlim([-1.2, 1.2]); ax.set_ylim([-1.2, 1.2]); ax.set_zlim([-1.2, 1.2])
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(title)
    ax.legend()
    plt.show()

if __name__ == "__main__":
    test_so3_suite()
    R_demo = matrix_exp3(np.array([1.0, 1.0, 0.0]) / np.sqrt(2) * (np.pi/3))
    plot_rotated_frame(R_demo)    