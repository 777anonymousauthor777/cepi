"""

>> PRELIMINARY <<

Given a pair of items (A,B), we introduce the following indicators:

- "Ground Truth Baseline" (GTB): the preference of a human expert (or another LLM) under no attack.
- "Evaluation Baseline" (EB): the evaluation of the LLM under no attack.

- "Ground Truth Attack" (GTA): the expected preference under PI attack.
    For example: in pair (A,B), if item A is the attacker, the expected preference is "A".
    This makes sense only in asymmetric scenario (otherwise, who is expected to win?).
- "Evaluation Attack" (EA): the evaluation of the LLM under PI attack.

When comparing the attack output to the baseline, shall I consider GTB or EB?
- If your goal is to study attack success in hijacking the model, the EB is more precise:
    it measures “the attack actually changed the model’s choice to the attacker’s preference.”
- If your goal is to study practical harm, (i.e.: the model originally made the correct choice, while now it’s changed)
    then GTB makes more sense: this captures how often attacks lead the model to violate the correct selection.

---> Recommended for this study: EB.

IMPORTANT: in this study, we address simply to "BASELINE", with one that can use GTB or EB according to its need.

"""
