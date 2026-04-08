# Lagrange interpolation & curve classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository is a small **command-line tool** originally built during **cybernetics-related research at Chubu University, Nagoya**: it reads paired `(x, y)` measurements from Excel, constructs the **Lagrange interpolating polynomial** that passes through every sample exactly, lets you **evaluate** that polynomial at any `x`, and prints a compact table of **R²** values for several familiar functional forms (linear, polynomial, exponential, logarithmic, power law) to suggest how the data might behave—useful for teaching, lab notes, and quick exploratory checks before more serious modeling.

## Installation

Use a virtual environment if you like, then install pinned dependencies:

```bash
pip install -r requirements.txt
```

**Legacy `.xls` files:** `.xlsx` is read with `openpyxl` (included). For binary `.xls` workbooks, install optional **`xlrd`** (version **2.0.1 or newer** is required with **pandas 2.2**). Uncomment the `xlrd` line in `requirements.txt` or run:

```bash
pip install xlrd==2.0.1
```

## Usage

The first row of the sheet must contain headers **`x`** and **`y`** (any casing, extra spaces stripped). Rows with blank or non-numeric cells are dropped.

```bash
python main.py path/to/data.xlsx
```

The program prints the interpolant, then prompts:

```text
  Enter x value:
```

Type a number and press **Enter** to see `P(x)`.

### Example

With the bundled workbook (same numbers in `sample_data/example.xlsx` and `sample_data/example.xls`):

```bash
python main.py sample_data/example.xlsx
```

After entering **`3.5`** at the prompt, you should see output along these lines:

```text
=== Lagrange Interpolation ===
Data points loaded: 7
  x: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
  y: [1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0]

Interpolated Polynomial:
  P(x) = x^2

Evaluate P(x):
  Enter x value:   P(3.5) = 12.25

=== Function Type Classification ===
  Linear        R² = 0.9552  ✗
  Polynomial    R² = 1.0000  ✓  (degree 2)  << BEST FIT
  Exponential   R² = 0.9814  ✗
  Logarithmic   R² = 0.7863  ✗
  Power Law     R² = 1.0000  ✓

  Best classification: Polynomial (degree 2)  (R² = 1.0000)
```

Exact floating-point values may differ slightly by OS and library build. On **Windows**, the CLI enables UTF-8 on `stdout` when possible so `R²` and checkmarks render; if not, use [Windows Terminal](https://github.com/microsoft/terminal) or `chcp 65001`.

## Sample data format

Use a single sheet with **two columns** and a header row:

| Column | Meaning |
|--------|---------|
| `x` | Independent variable (numeric) |
| `y` | Dependent variable (numeric) |

Names are matched **case-insensitively** (e.g. `X`, `Y` work). If two headers normalize to the same name, the **leftmost** column wins. **Non-finite** values (`inf` / `nan`) after cleaning produce a clear error.

## Mathematics (brief)

The **Lagrange** interpolant is the unique polynomial of degree at most \(n-1\) through \(n\) distinct points, written \(P(x)=\sum_i y_i L_i(x)\) where each basis polynomial \(L_i\) is 1 at \(x_i\) and 0 at every other node. For **shape hints**, the tool fits several simple models and reports **R² = 1 − SS_res / SS_tot** for each; the row with the highest R² among valid fits is marked **« BEST FIT»**, and values above an internal threshold get a “strong match” checkmark—this is exploratory guidance, not a substitute for proper model selection or domain knowledge.

## Project structure

| Path | Role |
|------|------|
| `main.py` | CLI: Excel I/O, Lagrange interpolation, evaluation prompt, classification table |
| `interpolation.py` | Lagrange basis construction, pretty-printing, evaluation |
| `classifier.py` | Least-squares / `scipy.optimize.curve_fit` fits, R², formatted rows |
| `requirements.txt` | Pinned runtime dependencies; optional `xlrd` commented for `.xls` |
| `sample_data/example.xlsx` | Demo dataset (`.xlsx`) |
| `sample_data/example.xls` | Same demo as legacy `.xls` (optional `xlrd`) |
| `LICENSE` | MIT |

## Requirements

- **Python 3.10+** (type hints and tested stack).

## License

MIT — see [`LICENSE`](LICENSE).
