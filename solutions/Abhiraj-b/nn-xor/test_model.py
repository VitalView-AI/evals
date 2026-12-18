from model import output
import numpy as np
def test_model():
    expected=np.array([[0],[1],[1],[0]])

    predictions=(output>0.5).astype(int)
    np.testing.assert_array_equal(predictions,expected)