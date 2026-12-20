# Capstone 3 Brief - A Small Original Study

Course: Advanced Machine Learning - The Complete Course (Capstone 3,
closing Module 3 and the course)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Capstone 1 checked a claim. Capstone 2 built an artefact and took it
apart. This capstone asks for the whole research motion in miniature:
reproduce a paper's key result, then attempt one genuine extension -
a new setting, a new baseline, or a stress test the paper omitted -
and write the study up in paper format, with a full reproducibility
package as a first-class deliverable. A paper is read to be tested,
and a study is designed to be rerun.

## The shortlist (choose one)

Each seed is a Module 3 result the course itself measured, with the
extension its source left undone.

- Option One - the regulariser paper, stressed (MLA 3.04). The
  topic's fictional teaching paper (invented for this course, and
  named as fictional wherever it appears) claims its two-component
  regulariser - label smoothing plus input jitter - correct on 420
  of 500 test cases against a baseline's 395. The course's
  reproduction rebuilt 402 against 394: the claimed gain of 25 cases
  rebuilt as 8. The paper reports no corrupted-input condition at
  all. Extension kind: the omitted stress test.
- Option Two - conformal coverage, split (MLA 3.03). The Coding
  Session's frozen, deliberately overconfident classifier, calibrated
  and conformalised: split conformal at ninety percent delivered
  measured coverage 0.905 on 4,000 fresh cases at an average set size
  of 1.46, and the Tutorial showed a marginal promise can hold
  overall while failing a subgroup (91 percent overall; 85 percent
  in one channel). Extension kind: a new setting - coverage and set
  size reported per subgroup, or under a stated input shift, against
  the marginal headline.
- Option Three - the graph gain, re-split (MLA 3.01). Two rounds of
  message passing scored 0.867 against a features-only 0.683 on the
  course's citation-style instrument - under a random split the
  Coding Session itself named as generous, because test papers sit
  beside training papers and lend them neighbourhood information.
  Extension kind: a new setting - the same builds under a split that
  withholds that neighbourhood lending, with the gain re-priced.

The learner's own seed: a gap from your own MLA 3.04 Tutorial
dissection may replace a shortlist seed, with the dissection
attached. The extension kind must still be named: new setting, new
baseline, or omitted stress test.

The grade does not depend on which seed you choose. It depends on
how faithfully you reproduce it and how honestly you extend it.

## Reproduce first, then extend once

The order is the discipline, and it is not negotiable. First,
reproduce: rebuild the seed's key result with its harness or your
faithful rebuild of it, and report claimed beside rebuilt, with a
discrepancy log, before any extension is run. An extension of an
unmeasured reproduction extends a rumour.

Then extend, exactly once. Name the kind, from the three the course
allows: a new setting the result was never tried in, a new baseline
the paper never faced, or a stress test the paper omitted. Record
the extension's prediction before its run: what will change, what
will not, and which measurement decides. A prediction written
afterwards is not a prediction. It is a story about a result.

## The deliverable (two parts, both first-class)

1. A write-up in paper format, following paper_template.md:
   abstract, method, results, limitations - the reproduction and
   the extension reported as one study, discrepancies in the
   results, not in a footnote.
2. A reproducibility package, following
   reproducibility_checklist.md: the code that produced every
   reported number, the seeds, the environment (library versions
   and hardware class), and data provenance (source, licence, and
   generation recipe for synthetic data).

Submit both parts together as an entry under capstone-3/submissions/.
A package that does not rerun to the reported numbers fails the
deliverable, however strong the write-up reads.

## Grading and the pass mark

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric is in rubric.md: correctness of reasoning and
implementation 30 percent; quality of evidence 30 percent; honesty
20 percent; communication in research format 20 percent - with the
reproducibility package graded as part of the evidence.

Three failures override the arithmetic. Reporting a number you did
not obtain fails the capstone outright. So does omitting a known
discrepancy. And so does submitting a reproducibility package that
does not rerun to the reported numbers - a discrepancy omitted by
construction. An extension that refutes its advance prediction,
reported and interpreted, is a finding, and findings pass.

## Practical rules

Keep the reproduction's settings beside your own; a number without
its settings is not evidence. Do not design the extension until the
reproduction exists in claimed-beside-rebuilt form. Report every
condition you ran - both stress levels, both halves of a prediction,
the fresh-set check and its weakest set. The companion Walkthrough
video works Option One through a complete study in the open (its
harness is walkthrough_study.py in this folder), so watch it before
you finalise your extension design.
