# DEL_1BM25AI428
10-week Deep Learning laboratory implementations in Python, NumPy, and PyTorch covering neural networks, backpropagation, optimization, CNNs, RNNs/LSTMs/GRUs, attention pooling, and Transformers, complete with VS Code scripts, terminal output logs (.txt), and visualization plots (.png).

# Deep Learning Laboratory (`1BM25AI428_Revathi R S_DEL`)

A structured collection of 10-week Deep Learning laboratory implementations developed and tested in **VS Code**, featuring modular Python scripts, automated visualization plots (`.png`), and saved console output logs (`.txt`).

## Topics & Lab Modules
* **Week 1:** Neuron activations and gradient flow (`week01_neuron_activations.py`)
* **Week 2:** Single-layer perceptron & NumPy MLP with backpropagation, numerical gradient checking, and weight initialization comparison (`week02_mlp_backprop.py`)
* **Week 3:** Gradient descent variants, momentum/adaptive optimizers, learning-rate scheduling, regularization, and Residual MLP vs. Plain MLP (`week03_optimization_regularization.py`)
* **Weeks 4–5:** NumPy 2D convolution & max-pooling, CIFAR-10 CNNs/ResNet blocks, pretrained fine-tuning, and Grad-CAM visualizations (`week04_numpy_conv_and_hf.py`, `week05_cifar_resnet_gradcam.py`)
* **Week 6:** Multi-kernel 1D Text CNN on AG News with gated convolution, character-ngram hash fusion, and typo-noise ablation (`week06_text_cnn_ablation.py`)
* **Weeks 7–8:** Vanilla RNN & Backpropagation Through Time (BPTT) in NumPy, plus PyTorch RNN, LSTM, GRU, and BiLSTM sequence sentiment classification (`week07_numpy_rnn_bptt.py`, `week08_rnn_lstm_gru_sentiment.py`)
* **Week 9:** BiGRU sequence classification with mean pooling, learned attention pooling, and gated attention (`week09_attention_pooling_gru.py`)
* **Week 10:** Compact Transformer Encoder from scratch for spoken-digit sequence classification and attention map visualization (`week10_transformer_from_scratch.py`)

## Repository Structure
* `week_01/` – `week_10/`: Weekly Python lab implementations
* `datasets/`: Bundled offline dataset subsets and helper utilities (`data_loader_utils.py`)
* `*.png`: Generated training curves, decision boundaries, feature maps, and attention heatmaps
* `*.txt`: Saved terminal output logs for lab submissions

## Environment & Usage
Built and tested on macOS using Python (`numpy`, `matplotlib`, `torch`, `torchvision`, `datasets`). Run any lab script from the repository root in VS Code:

```bash
python3 week_02/week02_mlp_backprop.py
