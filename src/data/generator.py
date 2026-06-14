import numpy as np
from sklearn.model_selection import train_test_split

def draw_circle(grid_size=14, noise=0.1, random_state=None):
    """
    Draws a filled circle on a square grid with noise.
    """
    if random_state is not None:
        np.random.seed(random_state)
        
    img = np.zeros((grid_size, grid_size))
    center_x = grid_size / 2.0 + np.random.uniform(-1, 1)
    center_y = grid_size / 2.0 + np.random.uniform(-1, 1)
    # Radius between 25% and 35% of grid size
    radius = np.random.uniform(grid_size * 0.25, grid_size * 0.35)
    
    y, x = np.ogrid[:grid_size, :grid_size]
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Fill circle
    img[dist_from_center <= radius] = 1.0
    
    # Add noise
    if noise > 0:
        img += np.random.normal(0, noise, img.shape)
        
    return np.clip(img, 0.0, 1.0)

def draw_square(grid_size=14, noise=0.1, random_state=None):
    """
    Draws a filled square on a square grid with noise.
    """
    if random_state is not None:
        np.random.seed(random_state)
        
    img = np.zeros((grid_size, grid_size))
    center_x = int(grid_size / 2 + np.random.randint(-1, 2))
    center_y = int(grid_size / 2 + np.random.randint(-1, 2))
    # Half width between 20% and 30% of grid size
    w = int(np.random.uniform(grid_size * 0.20, grid_size * 0.30))
    
    x_min = max(0, center_x - w)
    x_max = min(grid_size, center_x + w + 1)
    y_min = max(0, center_y - w)
    y_max = min(grid_size, center_y + w + 1)
    
    img[y_min:y_max, x_min:x_max] = 1.0
    
    if noise > 0:
        img += np.random.normal(0, noise, img.shape)
        
    return np.clip(img, 0.0, 1.0)

def draw_triangle(grid_size=14, noise=0.1, random_state=None):
    """
    Draws a filled triangle pointing upwards on a square grid with noise.
    """
    if random_state is not None:
        np.random.seed(random_state)
        
    img = np.zeros((grid_size, grid_size))
    
    # Define vertical bounds for triangle
    top_y = int(grid_size * 0.15 + np.random.randint(-1, 2))
    bottom_y = int(grid_size * 0.85 + np.random.randint(-1, 2))
    
    # Define horizontal bounds for base
    mid_x = grid_size / 2.0 + np.random.uniform(-0.5, 0.5)
    # Half base width
    w = np.random.uniform(grid_size * 0.25, grid_size * 0.35)
    
    left_x = mid_x - w
    right_x = mid_x + w
    
    # Fill triangle row by row
    h_triangle = bottom_y - top_y
    for y in range(top_y, bottom_y + 1):
        if y < 0 or y >= grid_size:
            continue
        # Fraction of height down
        fraction = (y - top_y) / h_triangle
        
        # Left boundary and right boundary at this y level
        curr_left = mid_x - fraction * (mid_x - left_x)
        curr_right = mid_x + fraction * (right_x - mid_x)
        
        x_start = max(0, int(np.floor(curr_left)))
        x_end = min(grid_size, int(np.ceil(curr_right)))
        
        img[y, x_start:x_end] = 1.0
        
    if noise > 0:
        img += np.random.normal(0, noise, img.shape)
        
    return np.clip(img, 0.0, 1.0)

def generate_shape_dataset(n_samples=300, grid_size=14, noise=0.1, test_size=0.2, random_state=42):
    """
    Generates a dataset of Circle (0), Square (1), and Triangle (2) images.
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : np.ndarray
        X has shape (N, 1, grid_size, grid_size)
        y has shape (N, 3) (one-hot encoded for Categorical Cross Entropy)
    y_train_labels, y_test_labels : np.ndarray
        Raw integer labels, shape (N,)
    """
    np.random.seed(random_state)
    
    samples_per_class = n_samples // 3
    # Ensure divisible
    actual_samples = samples_per_class * 3
    
    X = np.zeros((actual_samples, 1, grid_size, grid_size))
    y = np.zeros(actual_samples, dtype=int)
    
    for i in range(samples_per_class):
        # Class 0: Circle
        X[i, 0] = draw_circle(grid_size=grid_size, noise=noise)
        y[i] = 0
        
        # Class 1: Square
        X[samples_per_class + i, 0] = draw_square(grid_size=grid_size, noise=noise)
        y[samples_per_class + i] = 1
        
        # Class 2: Triangle
        X[2 * samples_per_class + i, 0] = draw_triangle(grid_size=grid_size, noise=noise)
        y[2 * samples_per_class + i] = 2
        
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Create one-hot labels for training/loss calculation
    y_train_oh = np.eye(3)[y_train]
    y_test_oh = np.eye(3)[y_test]
    
    return X_train, X_test, y_train_oh, y_test_oh, y_train, y_test
