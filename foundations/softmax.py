import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        z_shifted = z - np.max(z)
        probabs = np.exp(z_shifted) / np.sum(np.exp(z_shifted))
        return np.round(probabs, 4)