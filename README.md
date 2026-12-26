# Matrix Visualizer

Visualize **NumPy `ndarray`**, **PyTorch `Tensor`**, and **SciPy sparse matrices** directly inside VS Code during Python debugging — zero external Python/JS dependencies required.

![Matrix Visualizer Overview](images/viridis-demo.png)

## Features

- **1D / 2D / 3D+ Support**:
  - `1D`: colored value strip + inline bar chart
  - `2D`: scrollable matrix grid with sticky row/column headers and per-cell values
  - `3D+`: interactive row/column axis selectors and per-axis slice sliders
- **Multiple Matplotlib-style Colormaps**: `viridis` (default), `plasma`, `inferno`, `magma`, `turbo`, `coolwarm`, `RdBu_r`, `gray`
- **Normalization Modes**: `linear (min → max)`, `symmetric (-|max| → +|max|)`, `log10(|x|)`
- **Multi-Variable Tab Bar**: track multiple variables (`P`, `X`, `K`, `H[:10,:10]`, …) in one unified panel with auto-refresh on step (`F10`/`F11`)
- **Drag-Select Region Stats**: left-click drag any rectangle to compute live `min / max / mean / std / sum` alongside global stats
- **Live Cell Editing**: double-click any cell to edit its value directly in the paused Python debug frame (`Enter` to apply, `Esc` to cancel)

## Usage

1. Set a breakpoint in Python and start debugging (`debugpy`).
2. Right-click any array/tensor in **Variables → Locals** and select **Matrix Visualizer** (or select an expression in the editor and press `Ctrl+Shift+M`).
3. Use the top **tab bar** (`+ Add`) to monitor multiple variables side by side while stepping (`F10` / `F11`).
4. Left-click drag any region to see its live statistics (`min / max / mean / std / sum`), or **double-click** any cell to modify its value in memory.

### Live Debugging Example (EKF-SLAM Covariance Matrix `P`)

![VS Code Live Debugging Demo](images/demo-vscode.jpg)
