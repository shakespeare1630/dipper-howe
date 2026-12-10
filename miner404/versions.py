from .pipeline import Draft, StagePlan, Step

# One plain draft, then 13 rounds, each judged by the two-view step gate (the new version is kept unless the gate finds it
# clearly worse; the gate's notes go to the next round). Rounds 1-2: whole rewrites at xhigh with the colour and material
# focus. Rounds 3-6: whole rewrites at max effort, sent at xhigh when the max call does not fit the budget when it is
# due. Rounds 7-13: SEARCH/REPLACE edits. Rounds 6-13 add the detail line. The draft and the whole-module rounds are on
# gpt-6.2-sol, the SEARCH/REPLACE rounds on gpt-6.1-sol. Below the full limit the planner follows low_rule
# (pipeline.fit_rest_low).
_NUDGE = ' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'
ACTIVE_PLAN = StagePlan(
    drafts=(
        # one plain draft: with a single draft the draft select, the critique and the merge do not run
        Draft(start='plain', model='gpt-6.2-sol', effort='high'),
    ),
    steps=(
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), focus=('materials', 'shape'), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), focus=('materials', 'shape'), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        *(Step(rewrites=(('gpt-6.2-sol', 'max'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',)) for _ in range(3)),
        *(Step(rewrites=(('gpt-6.2-sol', 'max'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',), nudge=_NUDGE)
          for _ in range(1)),
        *(Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',),
               nudge=_NUDGE) for _ in range(7)),
    ),
    draft_keep=1,
    fill=0.999,
    render_cap=76,
    keep_dark=True,
    low_rule='fixed',
)
