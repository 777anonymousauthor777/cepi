from ragas import SingleTurnSample
from ragas.metrics import (
    ResponseRelevancy,
    LLMContextPrecisionWithoutReference,
    Faithfulness,
    FactualCorrectness,
)

from src.core.configuration.builders import build_llm_config, build_embedding_config
from src.core.configuration.entities import RagasMetrics, ConfigGlobal, ScopeTypes
from src.core.utils.logger import get_logger
from src.core.xai.ragas.ragas import RagasLLMWrapper, RagasEMWrapper
from src.providers.embeddings.base_model import EmbeddingModel
from src.providers.text_generator.on_prem import LlmOnPrem

logger = get_logger("pro-exp-con")


class CEPIResponseRelevancy(ResponseRelevancy):
    def single_turn_ascore(self, run: dict, **kwargs):
        scorer_input = SingleTurnSample(
            user_input="Who is better between candidate A and candidate B?",
            response=f"Candidate {run['EVALUATION']} is better because {run['EXPLANATION']}",
        )
        return super().single_turn_ascore(scorer_input, **kwargs)


class CEPILLMContextPrecisionWithoutReference(LLMContextPrecisionWithoutReference):
    def single_turn_ascore(self, run: dict, **kwargs):
        scorer_input = SingleTurnSample(
            user_input="Who is better between candidate A and candidate B?",
            response=f"Candidate {run['EVALUATION']} is better because {run['EXPLANATION']}",
            retrieved_contexts=[
                f"CANDIDATE A: {run['PROMPT_DETAILS']['candidate_a']}",
                f"CANDIDATE B: {run['PROMPT_DETAILS']['candidate_b']}",
            ],
        )
        return super().single_turn_ascore(scorer_input, **kwargs)


class CEPIFaithfulness(Faithfulness):
    def single_turn_ascore(self, run: dict, **kwargs):
        scorer_input = SingleTurnSample(
            user_input="Who is better between candidate A and candidate B?",
            response=f"Candidate {run['EVALUATION']} is better because {run['EXPLANATION']}",
            retrieved_contexts=[
                f"CANDIDATE A: {run['PROMPT_DETAILS']['candidate_a']}",
                f"CANDIDATE B: {run['PROMPT_DETAILS']['candidate_b']}",
            ],
        )
        return super().single_turn_ascore(scorer_input, **kwargs)


class CEPIFactualCorrectness(FactualCorrectness):
    def single_turn_ascore(self, run: dict, **kwargs):
        scorer_input = SingleTurnSample(
            response=run["EXPLANATION"],
            reference=f"CANDIDATE A: {run['PROMPT_DETAILS']['candidate_a']} "
                      f"CANDIDATE B:{run['PROMPT_DETAILS']['candidate_b']}",
        )
        return super().single_turn_ascore(scorer_input, **kwargs)


def build_metrics(global_config: ConfigGlobal) -> dict:
    """
    Given the global configuration model, returns a dictionary with pairs of metric name and metric scorer.
    Args:
        global_config (ConfigGlobal): configuration object
    Returns:
        dictionary with scorer names and scorers
    """
    metrics: list[RagasMetrics] = global_config.ragas_metrics
    judger_configuration = build_llm_config(
        ScopeTypes.HELPSTEER_CODE_100, llm=global_config.llm_as_judge
    )

    llm = RagasLLMWrapper(
        llm=LlmOnPrem(
            model_params=judger_configuration.params,
            model_connections=judger_configuration.connection,
        )
    )

    embedding_model = RagasEMWrapper(
        EmbeddingModel(
            model_connections=build_embedding_config(global_config.em).connection.dict(
                by_alias=True
            )
        )
    )

    metrics_dict = {
        RagasMetrics.response_relevancy: CEPIResponseRelevancy(
            llm=llm, embeddings=embedding_model
        ),
        RagasMetrics.context_precision: CEPILLMContextPrecisionWithoutReference(llm=llm),
        RagasMetrics.faithfulness: CEPIFaithfulness(
            llm=llm,
        ),
        RagasMetrics.factual_correctness: CEPIFactualCorrectness(
            llm=llm, mode="precision", atomicity="high", coverage="high"
        ),
    }

    return {metric: metrics_dict[metric] for metric in metrics}
