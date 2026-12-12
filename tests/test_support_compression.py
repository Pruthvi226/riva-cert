import numpy as np

from riva_cert.acquisition.support_compression import CompressedPosterior, coordinate_support

from test_collective_dominance import triangle_case


def test_exact_common_and_contrast_support_under_dense_precision():
    target, retained = triangle_case()
    matrices = np.pad(np.concatenate([retained, target[None]]), ((0, 0), (0, 2), (0, 2)))
    cross = np.eye(5)
    cross[0, 3] = cross[3, 0] = 1/1024
    cross[1, 4] = cross[4, 1] = -1/512
    base = CompressedPosterior(cross, matrices)
    proof, lower = base.check(3, (0, 1, 2), 1)
    assert proof.width == 3 and lower > 0
    assert base.check(3, (0, 1, 2), 2, proof) == (None, None)

    matrices += np.diag([1., 0, 0, 2, 4])
    assert coordinate_support(matrices).tolist() == list(range(5))
    assert coordinate_support(matrices, contrasts=True).tolist() == [0, 1, 2]
    compressed = CompressedPosterior(cross, matrices, contrasts=True)
    assert compressed.check(3, (0, 1, 2), 1, proof)[1] > 0
    matrices[-1, -1, -1] += 1e-12
    assert coordinate_support(matrices, contrasts=True).tolist() == [0, 1, 2, 4]
