import numpy as np
def is_so3(R: np.ndarray, tol: float = 1e-6) -> bool:
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False
    ortho_err = np.linalg.norm(R.T @ R - np.eye(3))
    det_err = abs(np.linalg.det(R) - 1.0)

    return ortho_err < tol and det_err < tol


def rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])
def rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])
def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])

def vec_to_so3(omega: np.ndarray) -> np.ndarray:
    w = np.asarray(omega, dtype=float).reshape(3)
    return np.array([[0, -w[2], w[1]],
                     [w[2], 0, -w[0]],
                     [-w[1], w[0], 0]])
def so3_to_vec(so3_mat: np.ndarray) -> np.ndarray:
    M = np.asarray(so3_mat, dtype=float)
    return np.array([M[2, 1], M[0, 2], M[1, 0]])

def axis_angle_to_rot(axis: np.ndarray, theta: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float).reshape(3)
    norm = np.linalg.norm(axis)
    if norm < 1e-12 or abs(theta) < 1e-12:
        return np.eye(3)
    omega_hat = axis / norm
    K = vec_to_so3(omega_hat)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def matrix_exp3(omega_theta: np.ndarray) -> np.ndarray:
    omega_theta = np.asarray(omega_theta, dtype=float).reshape(3)
    theta = np.linalg.norm(omega_theta)
    if theta < 1e-12:
        return np.eye(3)
    return axis_angle_to_rot(omega_theta / theta, theta)

def matrix_log3(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    cos_theta = (np.trace(R) - 1) / 2
    if cos_theta >= 1.0 - 1e-12:
        return 0.5 * so3_to_vec(R - R.T)
    if cos_theta <= -1.0 + 1e-12:
        diag = np.diag(R)
        idx = int(np.argmax(diag))

        col = R[:, idx].copy()
        col[idx] += 1.0
        axis = col / np.sqrt(2.0 * (1.0 + diag[idx]))
        return axis * np.pi

    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    omega_hat_skew = (R - R.T) / (2 * np.sin(theta))
    return so3_to_vec(omega_hat_skew) * theta