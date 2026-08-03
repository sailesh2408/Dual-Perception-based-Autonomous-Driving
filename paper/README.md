# Dual-Perception Planner — Journal Manuscript

## Files
- `dual_perception_planner.tex` — complete Springer Nature manuscript
- `sn-bibliography.bib` — references (Hydra-MDP, CarLLaVA, ZERON, CaRINA, etc.)

## Compile (requires Springer template)
Download the Springer Nature LaTeX template and copy these into this folder:
- `sn-jnl.cls`
- `sn-mathphys-num.bst` (or the `.bst` matching your `\documentclass`)

Then:
```bash
cd paper
pdflatex dual_perception_planner
bibtex dual_perception_planner
pdflatex dual_perception_planner
pdflatex dual_perception_planner
```

## Before submission
1. Replace placeholder authors/affiliations in the `.tex` file.
2. Add quantitative Leaderboard 2.0 results once CARLA evaluation is complete (Section 6).
3. Optional: export architecture diagram as PDF and replace TikZ figure if journal prefers external figures.
