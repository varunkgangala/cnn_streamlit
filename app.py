import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import modules from src
from src.data.generator import generate_shape_dataset
from src.models.layers import Dense, Conv2D, MaxPool2D, Flatten, ReLU, Softmax
from src.models.optimizers import SGD, Adam
from src.models.network import Sequential, CCE
from src.utils.metrics import (
    calculate_accuracy, 
    classification_report_metrics, 
    confusion_matrix
)
from src.utils.visualization import (
    plot_image_grid, 
    plot_conv_filters, 
    plot_feature_maps, 
    plot_training_curves
)

# Page Configuration
st.set_page_config(
    page_title="CNN Playground Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Styling
st.markdown("""
<style>
    .reportview-container {
        background-color: #0E1117;
    }
    .metric-card {
        background-color: #1A1C23;
        border: 1px solid #31333F;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1E2028;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #FAFAFA;
        border: 1px solid #31333F;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0E1117;
        border-bottom: 2px solid #00F260;
    }
</style>
""", unsafe_allow_html=True)

st.title("Convolutional Neural Network (CNN) Playground Dashboard")
st.markdown("Build, train, and visualize a CNN in real-time. Witness what kernels see at each activation layer!")

# ---------------- SIDEBAR ----------------
st.sidebar.header("🔧 CNN Settings")

# 1. Dataset Settings
st.sidebar.subheader("📊 Shapes Dataset")
n_samples = st.sidebar.slider("Number of Images", 150, 600, 300, step=30)
noise = st.sidebar.slider("Pixel Noise Level", 0.0, 0.4, 0.1, step=0.05)
test_split = st.sidebar.slider("Test Split Size", 0.1, 0.4, 0.2, step=0.05)
random_seed = st.sidebar.number_input("Random Seed", value=42, step=1)

# 2. Model Architecture Settings
st.sidebar.subheader("🏗️ CNN Architecture")
conv_filters = st.sidebar.selectbox("Conv2D Filters", [4, 8], index=1)
kernel_size = 3 # Fixed 3x3 for simplicity and speed
pool_size = 2 # Fixed 2x2 pooling
fc_neurons = st.sidebar.slider("Dense Hidden Neurons", 8, 32, 16, step=4)

# 3. Hyperparameters
st.sidebar.subheader("⚡ Training Hyperparameters")
optimizer_choice = st.sidebar.selectbox("Optimizer", ["Adam", "SGD"])
lr = st.sidebar.number_input("Learning Rate", min_value=0.0001, max_value=1.0, value=0.005, format="%.4f")
epochs = st.sidebar.slider("Epochs", 5, 150, 40, step=5)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64])
reg_lambda = st.sidebar.slider("L2 Regularization (λ)", 0.0, 0.1, 0.0, step=0.001, format="%.4f")

# Initialize Session States
if "model" not in st.session_state:
    st.session_state.model = None
if "history" not in st.session_state:
    st.session_state.history = None
if "is_trained" not in st.session_state:
    st.session_state.is_trained = False
if "dataset" not in st.session_state:
    st.session_state.dataset = None

# Refresh dataset if configurations change
data_hash = f"{n_samples}_{noise}_{test_split}_{random_seed}"
if "data_hash" not in st.session_state or st.session_state.data_hash != data_hash:
    st.session_state.data_hash = data_hash
    st.session_state.is_trained = False
    st.session_state.history = None
    
    # Generate Synthetic Dataset (14x14 grayscale images of Circles, Squares, Triangles)
    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = generate_shape_dataset(
        n_samples=n_samples,
        grid_size=14,
        noise=noise,
        test_size=test_split,
        random_state=random_seed
    )
    st.session_state.dataset = (X_train, X_test, y_train, y_test, y_train_labels, y_test_labels)

# Unpack dataset
X_train, X_test, y_train_loss, y_test_loss, y_train_labels, y_test_labels = st.session_state.dataset

# Tabs Setup
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Shapes Dataset Explorer", 
    "🚀 Model Training", 
    "🧪 Performance Evaluation", 
    "🔌 Feature Maps Visualizer"
])

# ---------------- TAB 1: SHAPES DATASET EXPLORER ----------------
with tab1:
    st.header("Image Dataset Exploration")
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Sample Shape Images")
        # Plot sample grid
        fig_grid = plot_image_grid(X_train, y_train_labels, num_images=12)
        st.pyplot(fig_grid)
        plt.close(fig_grid)
        
    with col2:
        st.subheader("Dataset Parameters")
        st.write(f"**Total Samples**: {len(X_train) + len(X_test)}")
        st.write(f"**Train Samples**: {len(X_train)}")
        st.write(f"**Test Samples**: {len(X_test)}")
        st.write(f"**Image Dimensions**: `14x14` pixels (Grayscale)")
        st.write(f"**Classes**: Circles (0), Squares (1), Triangles (2)")
        
        # Class Counts Table
        counts = pd.Series(y_train_labels).value_counts()
        counts_df = pd.DataFrame({
            "Class": ["Circle (0)", "Square (1)", "Triangle (2)"],
            "Count": [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)]
        })
        st.table(counts_df)

# ---------------- TAB 2: MODEL TRAINING ----------------
with tab2:
    st.header("Interactive Training Environment")
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("Control Panel")
        start_btn = st.button("🚀 Train Convolutional Network", type="primary", use_container_width=True)
        
        st.markdown(f"""
        **CNN Architecture Configuration**:
        * **Input Shape**: `1 x 14 x 14`
        * **Conv2D**: `{conv_filters} filters` (3x3 kernels)
        * **ReLU Activation**
        * **MaxPool2D**: `2x2 pooling`
        * **Flatten**: `({conv_filters} * 6 * 6) = {conv_filters * 36} inputs`
        * **Dense Layer**: `{fc_neurons} neurons` (ReLU)
        * **Output Layer**: `3 classes` (Softmax)
        * **Loss**: `Categorical Cross Entropy`
        """)
        
    with col2:
        st.subheader("Live Training Output")
        
        metrics_container = st.empty()
        progress_bar = st.empty()
        chart_placeholder = st.empty()
        
        if start_btn:
            # 1. Compile model
            model = Sequential([
                Conv2D(in_channels=1, out_channels=conv_filters, kernel_size=kernel_size, init_method="xavier"),
                ReLU(),
                MaxPool2D(pool_size=pool_size),
                Flatten(),
                Dense(input_size=conv_filters * 6 * 6, output_size=fc_neurons, init_method="he"),
                ReLU(),
                Dense(input_size=fc_neurons, output_size=3, init_method="xavier"),
                Softmax()
            ])
            
            if optimizer_choice == "Adam":
                opt = Adam(lr=lr)
            else:
                opt = SGD(lr=lr, momentum=0.9)
                
            model.compile(loss_fn=CCE(), optimizer=opt)
            st.session_state.model = model
            
            # Reset History
            st.session_state.history = {
                "train_loss": [], "val_loss": [],
                "train_metric": [], "val_metric": []
            }
            
            fit_gen = model.fit_generator(
                X_train, y_train_loss,
                X_test, y_test_loss,
                epochs=epochs,
                batch_size=batch_size,
                reg_lambda=reg_lambda,
                metric_fn=calculate_accuracy
            )
            
            for epoch_data in fit_gen:
                curr_epoch = epoch_data["epoch"]
                
                # Update history
                st.session_state.history["train_loss"].append(epoch_data["train_loss"])
                st.session_state.history["val_loss"].append(epoch_data["val_loss"])
                st.session_state.history["train_metric"].append(epoch_data["train_metric"])
                st.session_state.history["val_metric"].append(epoch_data["val_metric"])
                
                progress_bar.progress(curr_epoch / epochs)
                
                # Render Metrics
                with metrics_container.container():
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Epoch", f"{curr_epoch}/{epochs}")
                    with c2:
                        st.metric("Train Loss", f"{epoch_data['train_loss']:.4f}")
                    with c3:
                        st.metric("Val Loss", f"{epoch_data['val_loss']:.4f}")
                    with c4:
                        st.metric("Val Accuracy", f"{epoch_data['val_metric']:.2%}")
                        
                # Update Curves (every 2 epochs for performance)
                if curr_epoch % 2 == 0 or curr_epoch == epochs or curr_epoch == 1:
                    with chart_placeholder.container():
                        fig_curves = plot_training_curves(st.session_state.history)
                        st.pyplot(fig_curves)
                        plt.close(fig_curves)
                        
            st.session_state.is_trained = True
            st.success("🎉 Convolutional network training completed!")
            
        elif st.session_state.is_trained and st.session_state.model is not None:
            # Re-render cached training metrics
            history = st.session_state.history
            with metrics_container.container():
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Epoch", f"{epochs}/{epochs}")
                with c2:
                    st.metric("Train Loss", f"{history['train_loss'][-1]:.4f}")
                with c3:
                    st.metric("Val Loss", f"{history['val_loss'][-1]:.4f}")
                with c4:
                    st.metric("Val Accuracy", f"{history['val_metric'][-1]:.2%}")
                    
            with chart_placeholder.container():
                fig_curves = plot_training_curves(history)
                st.pyplot(fig_curves)
                plt.close(fig_curves)
        else:
            st.info("💡 CNN is compiled. Click 'Train Convolutional Network' to start training on the shapes dataset.")

# ---------------- TAB 3: PERFORMANCE EVALUATION ----------------
with tab3:
    st.header("Performance Evaluation Breakdown")
    
    if st.session_state.is_trained and st.session_state.model is not None:
        model = st.session_state.model
        
        # Calculate full test set predictions in batches
        test_preds = model._predict_batches(X_test, 32)
        test_results = classification_report_metrics(test_preds, y_test_loss, y_test_labels)
        
        # Summaries
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Overall Test Performance")
            st.markdown(f"""
            - **Accuracy**: `{test_results['Accuracy']:.2%}`
            - **Precision (Macro)**: `{test_results['Precision']:.4f}`
            - **Recall (Macro)**: `{test_results['Recall']:.4f}`
            - **F1-Score (Macro)**: `{test_results['F1-Score']:.4f}`
            """)
            
        with col2:
            st.subheader("Confusion Matrix (Test Set)")
            preds_labels = np.argmax(test_preds, axis=1)
            cm, num_c = confusion_matrix(y_test_labels, preds_labels)
            
            fig_cm, ax_cm = plt.subplots(figsize=(5, 3.8))
            fig_cm.patch.set_facecolor('#0E1117')
            ax_cm.set_facecolor('#0E1117')
            
            sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", cbar=False, ax=ax_cm,
                        annot_kws={"size": 12, "weight": "bold"},
                        xticklabels=["Circle", "Square", "Triangle"],
                        yticklabels=["Circle", "Square", "Triangle"])
            
            ax_cm.tick_params(colors='#FAFAFA')
            ax_cm.set_title("Test Set Confusion Matrix", color='#FAFAFA', pad=10)
            ax_cm.set_xlabel("Predicted Label", color='#FAFAFA')
            ax_cm.set_ylabel("True Label", color='#FAFAFA')
            for spine in ax_cm.spines.values():
                spine.set_color('#31333F')
                
            st.pyplot(fig_cm)
            plt.close(fig_cm)
    else:
        st.info("💡 Model needs to be trained first to analyze evaluation metrics.")

# ---------------- TAB 4: FEATURE MAPS VISUALIZER ----------------
with tab4:
    st.header("Inner CNN Activation Visualizer")
    
    if st.session_state.is_trained and st.session_state.model is not None:
        model = st.session_state.model
        
        col1, col2 = st.columns([1, 4])
        with col1:
            st.subheader("Select Sample")
            sample_idx = st.slider("Test Image Index", 0, len(X_test) - 1, 0)
            
            # Extract sample
            sample_img = X_test[sample_idx:sample_idx+1]
            sample_actual_lbl = y_test_labels[sample_idx]
            class_names = ["Circle", "Square", "Triangle"]
            label_name = class_names[sample_actual_lbl]
            
            # Predict
            pred_probs = model.forward(sample_img)
            pred_lbl = np.argmax(pred_probs[0])
            pred_name = class_names[pred_lbl]
            
            st.markdown(f"""
            **Evaluation**:
            * **True Label**: `{label_name}`
            * **CNN Prediction**: `{pred_name}`
            * **Confidence**: `{pred_probs[0, pred_lbl]:.2%}`
            """)
            
        with col2:
            st.subheader("Visual Pathway (Activations)")
            # Plot the activations
            fig_pathway = plot_feature_maps(model, sample_img, label_name)
            st.pyplot(fig_pathway)
            plt.close(fig_pathway)
            
        st.markdown("---")
        st.subheader("Learned 2D Convolution Filters (Kernels)")
        st.markdown("These 3x3 matrices show the weights learned by the Conv2D layer. Positive weights are blue (detecting pixel regions), negative weights are red.")
        
        # Plot learned kernels from Conv2D layer (layer 0)
        fig_filters = plot_conv_filters(model.layers[0])
        st.pyplot(fig_filters)
        plt.close(fig_filters)
        
    else:
        st.info("💡 Train the CNN model to unlock activation visual maps and filter kernel visualization.")
