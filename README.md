# Interactive Convolutional Neural Network (CNN) Playground Dashboard

A production-grade interactive dashboard to design, train, and visualize a Convolutional Neural Network (CNN) in real-time. Built entirely with a custom NumPy-based modular backpropagation framework, this dashboard visualizes kernel filters and live feature maps (the visual activations) dynamically as training proceeds.

## Project Structure
```
cnn-playground-dashboard/
├── app.py                      # Streamlit entry point
├── requirements.txt            # Project dependencies
├── README.md                   # Setup and usage guide
├── src/                        # Core codebase
│   ├── __init__.py
│   ├── data/                   # Data generation and preprocessing
│   │   ├── __init__.py
│   │   └── generator.py        # Synthetic image generators (circles, squares, triangles)
│   ├── models/                 # Custom CNN engine
│   │   ├── __init__.py
│   │   ├── layers.py           # Conv2D, MaxPool2D, Flatten, Dense layers
│   │   ├── optimizers.py       # Adam & SGD optimizer implementations
│   │   └── network.py          # Sequential network logic & training hooks
│   └── utils/                  # Helper utilities and visualization
│       ├── __init__.py
│       ├── metrics.py          # Performance evaluation metrics
│       └── visualization.py    # Filter kernels, feature maps, and training curves
└── tests/                      # Automated test suite
    ├── __init__.py
    ├── test_layers.py          # Unit tests for Conv2D/MaxPool2D forward/backward passes
    └── test_network.py         # Integration training tests on shape dataset
```

## Features
- **Custom CNN Engine in NumPy**: Backpropagation implemented from scratch for Conv2D and MaxPool2D.
- **Interactive Feature Map Visualizer**: Select any input image and watch how it transforms through the network's convolutional and pooling layers.
- **Kernel Filter Heatmaps**: Watch the convolutional kernels learn to detect edges and shapes.
- **Multi-Class Classification**: Identifies Circles, Squares, and Triangles.
