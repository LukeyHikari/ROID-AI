# ROID-AI

An ROI-Guided Deformable Convolutional Neural Network architecture for anime video frame interpolation.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/LukeyHikari/ROID-AI.git
cd ROID-AI
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate the environment:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### 3. Install the project dependencies

> **Prerequisite:** This guide assumes that **PyTorch 2.11.0** is already installed and compatible with your CUDA version.

The required Python packages are listed in:

```text
docs/requirements.txt
```

Install them with:

```bash
pip install -r docs/requirements.txt
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
pip install cupy-cuda12x
```

## Usage

*Usage instructions will be added here.*

## Citation

*Citation information will be added here.*

## License

This project is licensed under the MIT License. See the LICENSE file for details.
