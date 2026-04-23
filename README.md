# lagrange-interpolation-cli

CLI tool: read paired (x, y) measurements from Excel, construct the Lagrange interpolant, evaluate at any point, and print exploratory curve-shape fits with R².

## Research context

Written for **motor adaptation and learning-curve** analysis during work at **Chubu University, Nagoya**. Behavioral experiments often yield **sparse, unevenly spaced** trial indices (or related time axes) and a **performance metric** (e.g. directional error or endpoint accuracy). The tool turns those discrete samples into the **unique polynomial** through the points so you can **evaluate between measured trials** and compare simple functional hypotheses before heavier modeling.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

## Run

```powershell
python -m lagrange_interpolation examples/motor_learning_curve.xlsx
```

The first row of the sheet must name columns **`x`** and **`y`** (case-insensitive). The program prints the interpolant, prompts for an evaluation abscissa (`Enter x value:`), then prints a small **R²** table (linear, polynomial, exponential, logarithmic, power law) as exploratory structure hints.

### Example session (illustrative)

```text
=== Lagrange Interpolation ===
Data points loaded: 9
  x: [1.0, 3.0, 5.0, 7.0, 10.0, 14.0, 19.0, 25.0, 32.0]
  y: [38.2, 29.4, 22.1, 16.8, 12.5, 8.9, 6.1, 4.2, 3.0]

Interpolated Polynomial:
  P(x) = ...

Evaluate P(x):
  Enter x value: 12
  P(12) = ...

=== Function Type Classification ===
  Linear        R² = ...
  Polynomial    R² = ...  << BEST FIT
  ...
```

Exact coefficients and R² values depend on the dataset and floating-point environment.

## Data format

| Column | Meaning |
|--------|---------|
| `x` | Trial index, block index, or another ordered independent variable |
| `y` | Performance metric in the same units as recorded in the experiment |

Rows with blank or non-numeric cells are dropped. Non-finite values after cleaning produce an error.

## Mathematics (brief)

**Lagrange interpolation** builds the unique polynomial of degree at most **n − 1** through **n** distinct points \((x_i, y_i)\), without assuming **uniform spacing** on the x-axis—only that the \(x_i\) are distinct. That matches **irregular trial sampling** better than methods tied to an evenly spaced grid.

The usual caveat applies: as **n** grows, high-degree polynomial interpolation can show **large oscillations between nodes** (Runge-type behavior) even when the curve hits every sample exactly. Treat this as a **modest-n exploratory** utility alongside domain judgment and more constrained statistical models.

## Repository layout

| Path | Role |
|------|------|
| `src/lagrange_interpolation/cli.py` | CLI: Excel I/O, interpolation, evaluation prompt, classification table |
| `src/lagrange_interpolation/interpolation.py` | Lagrange basis construction, display, evaluation |
| `src/lagrange_interpolation/classifier.py` | Least-squares / nonlinear fits, R², formatted rows |
| `src/lagrange_interpolation/__main__.py` | `python -m lagrange_interpolation` entry |
| `examples/motor_learning_curve.xlsx` | Example workbook (uneven trial spacing) |
| `pyproject.toml` | Package metadata and dependencies |
| `requirements.txt` | Pinned versions (same pins as `pyproject.toml`; optional reference) |
| `LICENSE` | MIT |

## License

MIT — see [`LICENSE`](LICENSE).
