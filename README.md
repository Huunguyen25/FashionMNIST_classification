# FashionMNIST Classification

Comparative Analysis of Multilayer Perceptrons and Convolutional Neural Networks on Fashion-MNIST.

## File structure

```text
FashionMNIST_classification/
├── cnn.py             # CNN training and evaluation
├── mlp.py             # MLP training and evaluation
├── data_loader.py     # Shared training, validation, and test loaders
├── read_MNIST.py      # Standalone dataset loading example
├── visualization.py   # Evaluation, learning curves, and confusion matrices
├── requirements.txt   # Python dependencies
├── data/              # Downloaded dataset (created automatically)
├── result/            # Generated plots in cnn/ and mlp/
└── README.md
```

## How to run

From the project directory, create a Python virtual environment and install dependencies:

```bash
python3 -m venv env
source env/bin/activate
python -m pip install -r requirements.txt
```

Run either model:

```bash
python mlp.py
python cnn.py
```

The first run downloads FashionMNIST to `data/mnist/` and requires internet access. Each script trains and evaluates its model, prints metrics, and saves plots to `result/mlp/` or `result/cnn/`. CUDA is used automatically when available; otherwise, training runs on the CPU.
