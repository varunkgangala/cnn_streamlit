import numpy as np

def calculate_accuracy(y_pred_probs, y_true):
    """
    Computes accuracy for multi-class.
    y_pred_probs: shape (N, C) (class probabilities)
    y_true: shape (N, C) (one-hot encoded) or (N,) (integer labels)
    """
    preds = np.argmax(y_pred_probs, axis=1)
    if y_true.ndim > 1 and y_true.shape[1] > 1:
        actuals = np.argmax(y_true, axis=1)
    else:
        actuals = y_true.squeeze()
        
    return np.mean(preds == actuals)

def confusion_matrix(y_true, y_pred):
    """
    Computes the confusion matrix.
    y_true: true class indices, shape (N,)
    y_pred: predicted class indices, shape (N,)
    """
    y_true = np.array(y_true).squeeze()
    y_pred = np.array(y_pred).squeeze()
    
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    num_classes = len(unique_classes) if len(unique_classes) > 1 else 3 # default to 3 for our shapes task
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm, num_classes

def classification_report_metrics(y_pred_probs, y_true_oh, y_true_labels):
    """
    Computes accuracy, precision, recall, and F1-score for multi-class classification.
    """
    preds = np.argmax(y_pred_probs, axis=1)
    actuals = y_true_labels.squeeze()
    
    classes = np.unique(actuals)
    precisions = []
    recalls = []
    f1s = []
    
    for c in range(3): # circles, squares, triangles
        tp = np.sum((preds == c) & (actuals == c))
        fp = np.sum((preds == c) & (actuals != c))
        fn = np.sum((preds != c) & (actuals == c))
        
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)
        
    return {
        "Accuracy": np.mean(preds == actuals),
        "Precision": np.mean(precisions),
        "Recall": np.mean(recalls),
        "F1-Score": np.mean(f1s)
    }
