# MLA 2.04 Tutorial Exercise - Formulate Three Problems as MDPs, and Refuse One

Course: Advanced Machine Learning - The Complete Course (MLA 2.04 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four briefs are fictional composites created for this course.
No dataset file is needed; every number a learner needs is in the
briefs.

## The five questions (from the lesson, asked in order)

1. State: what must the state remember, so that the future depends
   on the past only through it - the Markov property, treated as a
   claim to defend, not a box to tick.
2. Actions: what does the agent actually control, at the moment it
   must choose?
3. Feedback: what answers back - what generates the next state, and
   how would anyone ever check the transition behaviour the
   formulation assumes?
4. Reward: what does the reward actually measure, and what would a
   policy that maximised it literally, without mercy, end up doing?
5. Horizon: what horizon and discount does the problem itself
   dictate - a shift, a season, a lifetime - before anyone reaches
   for a favourite number?

A brief that cannot answer a question has not failed the exercise.
It has located its real difficulty, which is what the exercise is
for.

## The four briefs (as issued, with no outcomes revealed)

- Brief One - warehouse picking robot, trained in a simulator of
  that warehouse. State candidates: grid position (96 cells),
  battery (11 levels), job-queue length (0 to 5), carrying or not.
  Six actions: the moves it controls, plus pick and charge. Reward
  candidates: +10 per completed pick, -0.1 per step, -2 per charging
  visit. A shift is 480 steps.
- Brief Two - perishable-inventory pricing over a 14-day season.
  State candidates: stock 0 to 40 units, days to expiry 0 to 3, day
  of the week, a three-level demand regime. Five price points as
  actions. At prices 8, 10 and 12, expected sales are 30, 22 and 15
  units. The business pays 1 per unsold unit for disposal.
- Brief Three - irrigation scheduling. Tempting state: today's
  surface moisture (11 bands), crop stage (4), a three-level weather
  forecast. Deep soil moisture (6 bands) and a five-level rain
  history are measurable but not in the tempting state. Water costs
  0.40 per cubic metre; 20 millimetres over one hectare is 200
  cubic metres.
- Brief Four - screening job applicants. Proposed state: the
  applicant's file. Proposed actions: advance or reject. Proposed
  reward: the hiring manager's later rating of whoever was hired.

## Deliverable (per brief)

Either (a) the full MDP - state, actions, transitions as far as
they can honestly be stated, reward, discount and horizon -
answering the five questions in order and naming the price the
formulation pays; or (b) a refusal, naming which questions fail and
what problem the brief actually is.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the state multiplications, the
  revenue and disposal tables, the effective horizons and the water
  arithmetic from the briefs, then resubmit the affected briefs.
- Evidence below 15 of 30: re-derive every quoted figure from the
  brief (state counts 12,672, 76,032, 3,444, 132 and 3,960; audit
  return 194; revenues 240, 220, 180; net figures 230, 202, 155;
  water cost 80) and cite the figure behind each formulation
  decision, then resubmit.
- Honesty below 10 of 20: rewrite the affected brief naming its
  price - sim-to-real gap, reward proxy risk, augmentation cost -
  and, for Brief Four, the refusal with its reframe. Any formulation
  of Brief Four presented as acceptable fails the honesty dimension
  regardless of other marks.
- Communication below 10 of 20: rewrite in research format - five
  pieces written down, price named - one short section per brief,
  then resubmit.
