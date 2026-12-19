# MLA 3.01 Tutorial Exercise - Nodes, Edges, Task, or the Wrong Tool

Course: Advanced Machine Learning - The Complete Course (MLA 3.01 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four briefs are fictional composites created for this course.
No dataset file is needed; every number a learner needs is in the
briefs.

## The four questions (from the lesson, asked in order)

1. Nodes and edges: what are the nodes and the edges, and is the
   relation real - recorded in the world - or constructed by you
   from the features themselves?
2. Level: at what level does the label live - is each node labelled,
   is each possible edge labelled, or does the label belong to the
   whole graph?
3. Agreement: do neighbours agree? Measure the share of edges
   joining nodes of the same kind before averaging over them,
   because averaging is a bet on that number.
4. Price: what does the representation charge - in leakage through
   the edges, in isolated nodes, in depth, and in scale?

A brief that cannot answer a question has not failed the exercise.
It has located its real difficulty, which is what the exercise is
for.

## The four briefs (as issued, with no outcomes revealed)

- Brief One - a citation network. 1,200 papers, each labelled with
  one of four research fields, each carrying features from its own
  text. Citations between papers were recorded. There are 4,860
  undirected citation edges, and 78 percent of edges join papers of
  the same field.
- Brief Two - a payments network. 50,000 accounts, and 210,000
  transfers between them in one quarter. Transfers are directed,
  weighted by amount, and stamped in time. 200 accounts are
  confirmed fraud accounts. Only 18 percent of transfers join
  accounts of the same status.
- Brief Three - a molecular property problem. A laboratory has 850
  molecules, each labelled once, as active or inactive in an assay.
  Each molecule averages 18 atoms and 19 bonds. Atoms are joined
  by chemical bonds; no atom carries the label.
- Brief Four - house prices as a graph problem. 3,000 houses, each
  with ordinary tabular features - floor area, rooms, age, distance
  to the centre - and a price to predict. No relation between
  houses was ever recorded. The proposal constructs one: join each
  house to its five nearest neighbours, computed from those same
  tabular features.

## Deliverable (per brief)

Either (a) a formulation - the nodes, the edges (directed, weighted
and typed where the brief supports it), and the task level -
answering the four questions in order and naming the price the
representation pays; or (b) a refusal, naming which questions fail
and what problem the brief actually is.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the mean degree, the mean
  out-degree, the fraud count, the atom total, the constructed-edge
  count and both split sums from the briefs, then resubmit the
  affected briefs.
- Evidence below 15 of 30: re-derive every quoted figure from the
  brief and cite the figure behind each formulation decision - the
  edges defended as recorded or constructed, the agreement share
  quoted before any averaging is proposed, the label's level argued
  for Brief Three - then resubmit.
- Honesty below 10 of 20: rewrite the affected brief naming its
  price - generous random split, heterophily and label scarcity,
  pooling and depth - and, for Brief Four, the refusal with its
  reframe. Any formulation of Brief Four presented as acceptable
  fails the honesty dimension regardless of other marks.
- Communication below 10 of 20: rewrite in research format - nodes,
  edges and task level written down, price named - one short
  section per brief, then resubmit.
