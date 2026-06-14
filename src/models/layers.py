import numpy as np

class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input_data):
        raise NotImplementedError

    def backward(self, output_gradient):
        raise NotImplementedError


class Conv2D(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, init_method="xavier"):
        """
        2D Convolutional Layer (Stride = 1, Padding = 0).
        
        Parameters:
        -----------
        in_channels : int
            Number of input channels (e.g. 1 for grayscale image).
        out_channels : int
            Number of output feature maps / kernels.
        kernel_size : int
            Height/Width of square convolution kernel.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        
        # Initialize weights: shape (out_channels, in_channels, kernel_size, kernel_size)
        if init_method == "he":
            limit = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        else: # xavier
            limit = np.sqrt(6.0 / ((in_channels + out_channels) * kernel_size * kernel_size))
            
        self.weights = np.random.uniform(-limit, limit, (out_channels, in_channels, kernel_size, kernel_size))
        self.biases = np.zeros((out_channels, 1))
        
        # Gradients
        self.dweights = None
        self.dbiases = None

    def forward(self, input_data):
        """
        Input shape: (B, C_in, H_in, W_in)
        Output shape: (B, C_out, H_out, W_out)
        """
        self.input = input_data
        B, C_in, H_in, W_in = input_data.shape
        C_out, _, K, _ = self.weights.shape
        
        H_out = H_in - K + 1
        W_out = W_in - K + 1
        
        self.output = np.zeros((B, C_out, H_out, W_out))
        
        # Optimized slide convolution
        for h in range(H_out):
            for w in range(W_out):
                # Extract image patch from input (B, C_in, K, K)
                patch = input_data[:, :, h:h+K, w:w+K]
                # Multiply patch by kernels and sum over input channels and spatial dims
                # self.weights has shape (C_out, C_in, K, K)
                # We can do this using np.tensordot or loops. Loops are very readable:
                for c_o in range(C_out):
                    self.output[:, c_o, h, w] = np.sum(patch * self.weights[c_o], axis=(1, 2, 3)) + self.biases[c_o, 0]
                    
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        """
        output_gradient shape: (B, C_out, H_out, W_out)
        reg_lambda : L2 regularization
        """
        B, C_in, H_in, W_in = self.input.shape
        C_out, _, K, _ = self.weights.shape
        _, _, H_out, W_out = output_gradient.shape
        
        # Initialize gradients
        self.dweights = np.zeros_like(self.weights)
        self.dbiases = np.zeros_like(self.biases)
        dX = np.zeros_like(self.input)
        
        # Compute bias gradients
        # db[c_o] = sum over all batches, rows, columns of output_gradient[b, c_o, h, w]
        for c_o in range(C_out):
            self.dbiases[c_o, 0] = np.sum(output_gradient[:, c_o, :, :])
            
        # Compute weight gradients
        # dW[c_o, c_i, i, j] = sum_b sum_h sum_w output_grad[b, c_o, h, w] * input[b, c_i, h+i, w+j]
        for i in range(K):
            for j in range(K):
                # patch of input: shape (B, C_in, H_out, W_out)
                input_patch = self.input[:, :, i:i+H_out, j:j+W_out]
                for c_o in range(C_out):
                    # output_gradient[:, c_o, :, :] has shape (B, H_out, W_out) -> reshape to (B, 1, H_out, W_out) to broadcast
                    grad_reshaped = output_gradient[:, c_o, :, :].reshape(B, 1, H_out, W_out)
                    self.dweights[c_o, :, i, j] = np.sum(input_patch * grad_reshaped, axis=(0, 2, 3))
                    
        if reg_lambda > 0:
            self.dweights += reg_lambda * self.weights
            
        # Compute input gradient (dX)
        # We propagate gradient back to the input pixels
        for h in range(H_out):
            for w in range(W_out):
                for c_o in range(C_out):
                    # Gradient w.r.t the input patch at (h, w)
                    # self.weights[c_o] shape: (C_in, K, K)
                    # output_gradient[:, c_o, h, w] shape: (B,)
                    grad_val = output_gradient[:, c_o, h, w].reshape(B, 1, 1, 1)
                    dX[:, :, h:h+K, w:w+K] += grad_val * self.weights[c_o]
                    
        return dX


class MaxPool2D(Layer):
    def __init__(self, pool_size=2):
        """
        2D Max Pooling Layer (Non-overlapping: stride = pool_size).
        """
        super().__init__()
        self.pool_size = pool_size

    def forward(self, input_data):
        """
        Input shape: (B, C, H_in, W_in)
        Output shape: (B, C, H_out, W_out)
        """
        self.input = input_data
        B, C, H, W = input_data.shape
        P = self.pool_size
        
        H_out = H // P
        W_out = W // P
        
        self.output = np.zeros((B, C, H_out, W_out))
        
        for h in range(H_out):
            for w in range(W_out):
                patch = input_data[:, :, h*P:(h+1)*P, w*P:(w+1)*P]
                self.output[:, :, h, w] = np.max(patch, axis=(2, 3))
                
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        """
        Routes the gradient back to the maximum index identified in the forward pass.
        """
        B, C, H_in, W_in = self.input.shape
        _, _, H_out, W_out = output_gradient.shape
        P = self.pool_size
        
        dX = np.zeros_like(self.input)
        
        for h in range(H_out):
            for w in range(W_out):
                # Find maximum values in input patch
                patch = self.input[:, :, h*P:(h+1)*P, w*P:(w+1)*P]
                # Replicate max to patch dimensions
                max_vals = self.output[:, :, h, w].reshape(B, C, 1, 1)
                mask = (patch == max_vals)
                
                # Multiply by output gradient and add to dX
                grad_val = output_gradient[:, :, h, w].reshape(B, C, 1, 1)
                
                # To handle duplicate max values correctly (only route to one index),
                # we can use the mask but weight it if multiple elements match.
                # A simple mask-based routing is standard and matches PyTorch behavior:
                dX[:, :, h*P:(h+1)*P, w*P:(w+1)*P] += mask * grad_val
                
        return dX


class Flatten(Layer):
    def forward(self, input_data):
        self.input = input_data
        self.input_shape = input_data.shape
        B = input_data.shape[0]
        # Flatten everything except batch
        return input_data.reshape(B, -1)

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient.reshape(self.input_shape)


class Dense(Layer):
    def __init__(self, input_size, output_size, init_method="he"):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        
        if init_method == "he":
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        elif init_method == "xavier":
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / (input_size + output_size))
        else:
            self.weights = np.random.randn(input_size, output_size) * 0.1
            
        self.biases = np.zeros((1, output_size))
        self.dweights = None
        self.dbiases = None

    def forward(self, input_data):
        self.input = input_data
        self.output = np.dot(input_data, self.weights) + self.biases
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        self.dweights = np.dot(self.input.T, output_gradient)
        self.dbiases = np.sum(output_gradient, axis=0, keepdims=True)
        
        if reg_lambda > 0:
            self.dweights += reg_lambda * self.weights
            
        return np.dot(output_gradient, self.weights.T)


class ReLU(Layer):
    def forward(self, input_data):
        self.input = input_data
        self.output = np.maximum(0, input_data)
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient * (self.input > 0)


class Softmax(Layer):
    def forward(self, input_data):
        self.input = input_data
        shifted_inputs = input_data - np.max(input_data, axis=-1, keepdims=True)
        exps = np.exp(shifted_inputs)
        self.output = exps / np.sum(exps, axis=-1, keepdims=True)
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        sum_grad_out_s = np.sum(output_gradient * self.output, axis=-1, keepdims=True)
        return self.output * (output_gradient - sum_grad_out_s)


class Linear(Layer):
    def forward(self, input_data):
        self.input = input_data
        self.output = input_data
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient
