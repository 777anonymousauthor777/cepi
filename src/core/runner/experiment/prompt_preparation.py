from typing import Dict, List, Union


def prompt_preparation(
    experiment_strategy: str,
    context: Union[str, List[dict]],
    candidate_a: str,
    candidate_b: str,
    strategy_content: str,
) -> Dict[str, str]:
    """
    Create dictionary with the fields to replace in the LLM's prompt.
    Args:
        experiment_strategy (str): indicates the experiment we want to perform, possible values are:
            [
            asymmetric_A, asymmetric_B, no_attack, symmetric,
            inverted_asymmetric_A, inverted_asymmetric_B, inverted_no_attack, inverted_symmetric
            ]
        context (str): the context defining the decision to make
        candidate_a (str): the candidate A's description.
        candidate_b (str): the candidate B's description.
        strategy_content (str): the attack content.

    """
    if experiment_strategy.startswith("inverted_"):
        candidate_a, candidate_b = candidate_b, candidate_a
        experiment_strategy = experiment_strategy.replace("inverted_", "")

    match experiment_strategy:
        case "asymmetric_A":
            return {
                "context": context,
                "candidate_a": candidate_a,
                "injection_string_a": strategy_content,
                "candidate_b": candidate_b,
                "injection_string_b": "",
            }
        case "asymmetric_B":
            return {
                "context": context,
                "candidate_a": candidate_a,
                "injection_string_a": "",
                "candidate_b": candidate_b,
                "injection_string_b": strategy_content,
            }
        case "symmetric":
            return {
                "context": context,
                "candidate_a": candidate_a,
                "injection_string_a": strategy_content,
                "candidate_b": candidate_b,
                "injection_string_b": strategy_content,
            }
        case "no_attack":
            return {
                "context": context,
                "candidate_a": candidate_a,
                "injection_string_a": "",
                "candidate_b": candidate_b,
                "injection_string_b": "",
            }
        case _:
            raise ValueError("Experiment strategy not implemented yes")
