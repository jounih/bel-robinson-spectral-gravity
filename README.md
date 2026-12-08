# Spinning Kerr Black Holes, All-Multipole Tidal Love Duality Breaking, Ringdown Helicity Spectroscopy, and Zero-Pole Fractional Filters in Bel-Robinson Spectral Gravity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24972214.svg)](https://doi.org/10.5281/zenodo.24972214)

Standalone 14-page preprint, 3 vector figures, 188-check verification suite (`verify_paper.py`, +12 optional live GWOSC strain checks), and zero-Mathlib Lean 4.36.0 companion (`BelRobinsonSpectralGravity.lean`, 18 theorems, zero `sorry`, standard core axioms only).

- **Preprint PDF:** [`main.pdf`](main.pdf)
- **Zenodo Archive (v2.3.0):** [10.5281/zenodo.24972214](https://zenodo.org/records/24972214) (Concept DOI: `10.5281/zenodo.24972213`)

## Reproducibility

Run the standalone verification checks:

```bash
python3 -B -W error verify_paper.py
lean -DwarningAsError=true BelRobinsonSpectralGravity.lean
```

To rebuild the PDF from LaTeX source:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## License

Code and scripts are released under the [MIT License](LICENSE). The manuscript (`main.tex`, `main.pdf`) and figures are distributed under CC-BY-4.0 (matching the Zenodo record).
