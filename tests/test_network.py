import numpy as np
import pytest
from src.data.generator import generate_shape_dataset
from src.models.layers import Dense, Conv2D, MaxPool2D, Flatten, ReLU, Softmax
from src.models.optimizers import Adam
from src.models.network import Sequential, CCE
from src.utils.metrics import calculate_accuracy

def test_cnn_convergence_mock_shapes():
    """
    Integration test: trains a simple CNN on a small subset of the synthetic shapes
    dataset to ensure compilation, forward propagation, backpropagation, and loss
    reduction work correctly without any overflows or NaNs.
    """
    np.random.seed(42)
    
    # Generate a small dataset (15 samples)
    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = generate_shape_dataset(
        n_samples=15,
        grid_size=14,
        noise=0.05,
        test_size=0.2,
        random_state=42
    )
    
    # Simple CNN model: Input(1x14x14) -> Conv2D(2 filters) -> ReLU -> MaxPool2D -> Flatten -> Dense(3, Softmax)
    model = Sequential([
        Conv2D(in_channels=1, out_channels=2, kernel_size=3, init_method="xavier"),
        ReLU(),
        MaxPool2D(pool_size=2),
        Flatten(),
        Dense(input_size=2 * 6 * 6, output_size=3, init_method="xavier"),
        Softmax()
    ])
    
    opt = Adam(lr=0.01)
    loss_fn = CCE()
    model.compile(loss_fn, opt)
    
    # Train for 5 epochs
    fit_gen = model.fit_generator(
        X_train, y_train,
        X_test, y_test,
        epochs=5,
        batch_size=4,
        reg_lambda=0.0,
        metric_fn=calculate_accuracy
    )
    
    losses = []
    for epoch_data in fit_gen:
        losses.append(epoch_data["train_loss"])
        
    # Verify training loss is not NaN or infinite
    assert not np.isnan(losses[-1])
    assert not np.isinf(losses[-1])
    
    # Verify loss decreases between first and last epochs
    assert losses[-1] < losses[0]
