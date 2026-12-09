# Deep Learning Lab Programs — VS Code Edition (Weeks 1–10)

## How to Run in VS Code
1. Open the `DL_Lab_VSCode_Full` folder in **VS Code**.
2. Select your Python interpreter (`Cmd/Ctrl + Shift + P` -> `Python: Select Interpreter`).
3. Install base dependencies in the integrated terminal:
   ```bash
   pip install numpy matplotlib scikit-learn
   ```
   *(Optional, for PyTorch / Hugging Face sections in Weeks 3–10:)*
   ```bash
   pip install torch torchvision datasets huggingface_hub
   ```
4. Run any week script directly:
   ```bash
   python3 week_01/week01_neuron_activations.py
   python3 week_02/week02_mlp_backprop.py
   python3 week_04_05/week04_numpy_conv_and_hf.py
   python3 week_07_08/week07_numpy_rnn_bptt.py
   ```
