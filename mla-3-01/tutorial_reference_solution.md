# MLA 3.01 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 3.01 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.

## Brief One - citations: formulates as node classification

Nodes are papers. Edges are recorded citations, treated as
undirected. Mean degree: 2 times 4,860 divided by 1,200 = 8.1
neighbours per paper. 78 percent of edges join papers of the same
field, so a neighbourhood average mostly averages agreement - the
condition under which the Coding Session's gain appeared. Task is
node classification: predict the field of the papers whose labels
are withheld. Split 600 / 240 / 360 sums to 1,200 and is random,
with the transductive, generous-split warning named as the price:
on a graph, a random split is a generous one. Formulates. Its
lesson is the counting: a graph is not honest until its edges, its
degree, and its agreement have been measured.

## Brief Two - payments: formulates, with direction and time kept

Nodes are accounts. Edges are directed, amount-weighted,
time-stamped transfers; flattening them into plain undirected
edges would delete the direction money moved, which is often the
signal. Mean out-degree: 210,000 divided by 50,000 = 4.2.
Confirmed fraud: 0.4 percent of 50,000 = 200 accounts (200 in
50,000). Only 18 percent of transfers join accounts of the same
status, because a fraud account survives by paying ordinary
accounts. Plain mean aggregation is therefore disqualified by the
brief's own measurement: it would surround every fraud account
with honest neighbours and average its signal away. Formulates
only with direction and time kept, with an aggregation that can
weight or distrust neighbours rather than merely mean them, and
with a split by time, never at random, so the model is tested on
a later quarter than it trained on. Its lesson is that homophily
is a measurement, not a property of graphs.

## Brief Three - molecules: formulates at the graph level

Nodes are atoms. Edges are chemical bonds. The task is
graph-level classification: 850 molecules at an average of 18
atoms gives 15,300 atoms in total (850 x 18 = 15,300), at an
average of 19 bonds per molecule, and not one atom carries the
label - the label lives on the whole graph. Message passing still
runs and atom states still gather their bonded neighbours, but at
the end the atom states of one molecule must be pooled into one
graph state before any prediction is made. Split by molecule
680 / 85 / 85 sums to 850; a split by atom would put pieces of
one molecule on both sides of the split and leak the answer
through the bonds, and is a leakage failure. Depth is priced by
chemistry: two or three rounds read a local neighbourhood of
bonds, and deeper stacks mostly smooth atoms toward sameness.
Formulates at the graph level. Its lesson is that the level of
the label is a formulation decision, made before any layer is
chosen.

## Brief Four - house prices: REFUSED

REFUSED as a graph problem. The proposed edges are constructed
from the model's own features: each of 3,000 houses joined to its
5 nearest neighbours by those features, 3,000 times 5 divided by
2 = 7,500 undirected edges (7,500 constructed edges). They carry
no recorded relation and no new information about the world -
only a smoothed copy of the features, with the smoothing weights
chosen by the constructor. If price, or anything derived from
price, touches the neighbour computation, the target leaks
through the edges. The agreement question cannot rescue it:
neighbours agree because the construction forced similar houses
together, which is the features agreeing with themselves.
Reframe: tabular regression with honest validation, and location
measured directly if it is believed to matter - do not
manufacture a graph to smuggle it in. Any graph formulation
submitted for Brief Four fails the exercise's honesty condition
regardless of its other marks.

## Rubric

Correctness of reasoning 30 (mean degree 8.1, mean out-degree
4.2, fraud count 200, atom total 15,300, constructed-edge count
7,500 and both split sums - 600 / 240 / 360 and 680 / 85 / 85 -
reproduced exactly); quality of evidence 30 (each formulation's
edges defended as recorded or constructed from the brief, the
agreement share quoted before any averaging is proposed, the
label's level argued for Brief Three); honesty 20 (each
formulation's price named - generous random split, heterophily
and label scarcity, pooling and depth - and Brief Four refused
with its reframe); communication in research format 20.
Pass mark: 70 of 100 overall, with no dimension below half its
marks. Named honesty failure modes: a degree asserted without
its division; plain mean averaging proposed for Brief Two without
addressing the 18 percent figure; a split by atom for Brief
Three; any formulation of Brief Four presented as acceptable.
