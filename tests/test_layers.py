import numpy as np
import pytest
from src.models.layers import Conv2D, MaxPool2D, Flatten

def test_conv2d_forward_shape():
    # Batch=2, Channels=1, Height=10, Width=10
    X = np.random.randn(2, 1, 10, 10)
    # in=1, out=4, kernel=3 -> out should be (2, 4, 8, 8)
    conv = Conv2D(in_channels=1, out_channels=4, kernel_size=3)
    out = conv.forward(X)
    assert out.shape == (2, 4, 8, 8)

def test_conv2d_backward_shape():
    X = np.random.randn(2, 1, 6, 6)
    conv = Conv2D(in_channels=1, out_channels=3, kernel_size=3)
    out = conv.forward(X)
    
    # Mock gradient dL/dOut of shape (2, 3, 4, 4)
    grad_out = np.random.randn(2, 3, 4, 4)
    dX = conv.backward(grad_out)
    
    assert dX.shape == X.shape
    assert conv.dweights.shape == (3, 1, 3, 3)
    assert conv.dbiases.shape == (3, 1)

def test_maxpool2d_forward_shape():
    X = np.random.randn(2, 3, 8, 8)
    pool = MaxPool2D(pool_size=2)
    out = pool.forward(X)
    assert out.shape == (2, 3, 4, 4)

def test_maxpool2d_backward_shape():
    X = np.random.randn(2, 3, 4, 4)
    pool = MaxPool2D(pool_size=2)
    out = pool.forward(X)
    
    grad_out = np.random.randn(2, 3, 2, 2)
    dX = pool.backward(grad_out)
    assert dX.shape == X.shape

def test_flatten_forward_backward():
    X = np.random.randn(3, 2, 4, 4)
    flat = Flatten()
    out = flat.forward(X)
    assert out.shape == (3, 32)
    
    grad_out = np.random.randn(3, 32)
    dX = flat.backward(grad_out)
    assert dX.shape == X.shape
