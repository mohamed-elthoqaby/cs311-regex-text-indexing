# CS311 Phase 2: Text Indexing for Regular Expression Matching

- **Student:** Mohamed Atef Ali
- **ID:** 24030142
- **Course:** CS311 — Introduction to Theoretical Computer Science

## Original Paper Reference
- **Title:** *Text Indexing for Regular Expression Matching*
- **Authors:** Daniel Gibney and Sharma V. Thankachan (University of Central Florida)
- **Journal:** *Algorithms* (MDPI), Vol. 14, No. 5, Article 133, April 2021
- **DOI:** https://doi.org/10.3390/a14050133
- **Link:** https://www.mdpi.com/1999-4893/14/5/133

## Files in This Repository
- `regex_indexing.py` — Complete, self-contained Python implementation organized into 5 clear parts (Parse Tree + Star Contraction, Solution Graphs, Precomputed $\tau$-Index, $G$/$G^R$ BFS Traversal, and Thompson NFA Verification Baseline + Demo & Tests).
- `sample_outputs.txt` — Captured output from running `regex_indexing.py`.
- `requirements.txt` — Dependency note (Python 3.10+ standard library only).

## How to Run (VS Code or Terminal)
1. Open `regex_indexing.py` in **VS Code** and click the **Run (▶)** button at the top right, **or**
2. Run in terminal:
   ```bash
   python regex_indexing.py
   ```

## Simplifications & Differences from the Original Paper
1. **Matrix Multiplication:** Uses exact standard Boolean reachability rather than the asymptotic pointer-machine/randomized algorithms of Williams (2007) and Larsen & Williams (2017).
2. **Threshold $\tau$:** Uses small practical values (e.g., $\tau = 3$) because the number of precomputed patterns grows exponentially as $2^{O(\tau)}$.
3. **0-Based Indexing:** Uses Python's 0-based slice boundaries `0..|T|` instead of the paper's 1-based `1..|T|+1`.
4. **Scope:** Implements the executable indexing and query algorithms from **Section 3** (Section 2 consists of theoretical OMv/OMM hardness proofs).
