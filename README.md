74.3
Recipe: TSP-tour backbone through the peaks, then greedy addition of candidate chords between peaks and population-weighted k-means centres ranked by coverage gain plus detour reduction per km, then pruning redundant edges while holding coverage, detour and bridge limits; three fixed seeds, shortest valid network kept.
The change that saved the most track: allowing long chords (pairs up to 14 km) as candidates, so one straight segment covers a whole populated corridor instead of many short Delaunay hops.
Where it will fail: a sparse city whose real railway is short and covers few people, where our fixed ~75% coverage target overspends track; also cities where the real detour is unusually low.
Repo: https://github.com/totemshop9-hub/beat-the-slime-mould-entry/commit/8b1cbd82ca094dde2639bd7937b8f23a6203c519
