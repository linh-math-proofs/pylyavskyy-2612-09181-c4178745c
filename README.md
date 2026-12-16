# A Counterexample to Kazhdan–Lusztig Minimality for Positive Bases in S_10

**Author:** Linh V. H. Le (ORCID: [0009-0009-4743-5806](https://orcid.org/0009-0009-4743-5806))  
**Zenodo Archive (Concept DOI):** [https://doi.org/10.5281/zenodo.25033801](https://doi.org/10.5281/zenodo.25033801)  
**Source Problem:** [arXiv:2612.09181](https://arxiv.org/abs/2612.09181)  
**Read:** [Overview](OVERVIEW.pdf) · [Research Note](RESEARCH_NOTE.pdf)

## Quick Idea (Overview)

[![Research Overview](OVERVIEW.png)](OVERVIEW.pdf)

**Download:** [Overview PDF](https://github.com/linh-math-proofs/pylyavskyy-2612-09181-c4178745c/raw/main/OVERVIEW.pdf) · [Research Note PDF](https://github.com/linh-math-proofs/pylyavskyy-2612-09181-c4178745c/raw/main/RESEARCH_NOTE.pdf) · [Preview PDFs on Zenodo](https://doi.org/10.5281/zenodo.25033801)

Conjecture 6.2 (Minimality of the KL basis) of Pavlo Pylyavskyy (arXiv:2612.09181) asserts that for every positive basis (B_u) of R[S_n] and every w in S_n, the difference B_w - C_w is a nonnegative linear combination of the q = 1 Kazhdan–Lusztig elements C_v with v < w. We disprove this conjecture in S_10. Let ^2C = (A_u) denote the q = 1 specialization of the 2-canonical basis of Jensen and Williamson, written in the Kazhdan–Lusztig basis as A_u = C_u + sum_{y < u} X_{y,u} C_y with X_{y,u} = ^2m_{y,u}(1) >= 0. At the involutions v = 54321a9876 = w_0(S_5 x S_5) (length 20) and w = 89a4567123 (length 33, v < w, writing a for 10), setting A'_u = A_u for u != w and A'_w = A_w - (X_{v,w} + delta) C_v yields a positive basis A'(delta) of R[S_10] for every delta in (0, 3/2] (integral at delta = 1) with [C_v](A'_w - C_w) = -delta < 0. The proof combines a hand-proved reduction across all 18 generators and star-transport evaluation of the 2-canonical cushion X_{s_5 v, w} = 1 (via parabolic coset invariance and the S_8 Kashiwara–Saito cluster) with exact-integer verification of Kazhdan–Lusztig polynomials and four finite Bruhat-interval scans.

## Verification status

| check | result |
|---|---|
| Companion computational sanity check | PASS — [`scripts/verify_alt.py`](scripts/verify_alt.py) (finite/numerical checks accompanying the paper proof, not a formal proof; requires `pip install numba numpy`). |

## How to verify

**Prerequisites:**
- **Python 3.10+:** Install required packages: `pip install numba numpy`.

```bash
git clone https://github.com/linh-math-proofs/pylyavskyy-2612-09181-c4178745c
cd pylyavskyy-2612-09181-c4178745c
python3 -m pip install numba numpy
python3 scripts/verify_alt.py
```

## Repository layout

| path | what |
|---|---|
| [`OVERVIEW.pdf`](OVERVIEW.pdf) | Short standalone Overview of the result, obstruction, and proof mechanism |
| [`RESEARCH_NOTE.pdf`](RESEARCH_NOTE.pdf) / [`RESEARCH_NOTE.tex`](RESEARCH_NOTE.tex) | Complete self-contained Research Note (PDF and LaTeX source) |
| [`scripts/verify_alt.py`](scripts/verify_alt.py) | Independent standalone verification script(s) |
| [`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE) | Citation metadata and Apache-2.0 license |

## Notes

- **AI assistance.** The proof search, computational verification, and exposition were developed with extensive assistance from AI language models. AI systems are not authors; the author takes full responsibility for the released work.

## License

This repository is licensed under the Apache License, Version 2.0 (SPDX: `Apache-2.0`); see [`LICENSE`](LICENSE).

## Citation

Citation metadata is also provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{le_2026_pylyavskyy_2612_09181_c4178745c,
  author       = {Linh V. H. Le},
  title        = {A Counterexample to Kazhdan–Lusztig Minimality for Positive Bases in S_10},
  year         = {2026},
  doi          = {10.5281/zenodo.25033801},
  url          = {https://doi.org/10.5281/zenodo.25033801}
}
```
