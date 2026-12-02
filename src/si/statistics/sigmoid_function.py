import numpy as np


def sigmoid_function(X: np.ndarray) -> np.ndarray:

    """
    Computes the sigmoid function for the input values.
    X is clipped to [-500, 500] to avoid overflow in np.exp; below -500 the result is
    sigmoid(-500) ≈ 7e-218 instead of a smaller value (effectively 0).
    
    Parameters
    ----------
    X: np.ndarray
        The input values

    Returns
    -------
    sigmoid: np.ndarray
        The probability of the values being 1 (sigmoid function)
    """

    X = np.clip(X, -500, 500)
    return 1 / (1 + np.exp(-X))