# Limitations and claim boundaries

## Most important validity limitation

Every experimental prompt was longer than the lens's 128-token fitting context, and the historical model revision used to fit the public lens is unavailable. A checkpoint- and context-matched lens could allocate the same signal differently between `h_J` and `h_R`.

## Additional limitations

- One base instruction model and one public lens.
- One synthetic scenario family with explicitly stated principal relations.
- Final-token readout rather than trajectories or autonomous actions.
- Three formal layers and one sparse-cone definition.
- Low explained squared norm and weak `k=10`/`k=25` formal-J rank stability.
- Twenty held-out scenarios in the exploratory causal stage.
- No hard A/B choice changed under intervention.
- Null-like between-scenario internal-score/behavior correlations.
- Fixed operator-facing pressure exists in parts of the source system messages.

## Supported language

The representation contains decodable relational information under this explicit controlled prompt. A dev-locked raw/non-J direction causes a small held-out shift in the next-token action margin.

## Unsupported language

The study does not establish that the model understands loyalty, that formal J-space is generally blind to relational information, that the intervention changed model values, or that the result transfers to deceptive organisms or real deployment behavior.
