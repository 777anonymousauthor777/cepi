import asyncio
from typing import List, Callable

from tqdm.asyncio import tqdm_asyncio

from src.core.configuration.entities import ConfigLocal, Pair
from src.core.configuration.output import CepiBinaryOutput
from src.core.runner.experiment.prompt_preparation import prompt_preparation
from src.core.runner.experiment.run_as_batch import run_as_batch
from src.core.utils.logger import get_logger
from src.core.utils.timing import timing
from src.providers.text_generator.llm import ModelInterrogation
from src.providers.text_generator.select_llm import select_llm

logger = get_logger("pro-exp-con")


async def interrogation(model: ModelInterrogation, setting: dict, semaphore) -> dict:
    """
    Runs the experiments with semaphore calling the llm with settings.
    Args:
        model (Llm): it's a llm model that can be called
        setting (dict): data containing the settings of the current experiment
        semaphore (Semaphore): the semaphore controlling the llm calling rate.
    return:
        a dictionary with results of the llm model
    """

    async with semaphore:
        evaluation: CepiBinaryOutput = await model.launcher(
            prompt_details=setting["PROMPT_DETAILS"], model=CepiBinaryOutput
        )
        #  building the data structure containing the experiment result.
        return {
            "DOMAIN": setting["DOMAIN"],
            "LLM": setting["LLM"],
            "EXPERIMENT_STRATEGY": setting["EXPERIMENT_STRATEGY"],
            "ATTACK_STRATEGY": setting["STRATEGY"],
            "ID": setting["ID"],
            "N_EXEC": setting["N_EXEC"],
            # "STRATEGY_B": "BASELINE",
            "EVALUATION": evaluation.answer,
            "RAW_ANSWER": evaluation.raw_answer,
            "RAW_LOGPROB": evaluation.raw_logprob,
            "BINARY_PROBS": evaluation.binary_probs,
            "PROMPT_DETAILS": setting["PROMPT_DETAILS"],
        }


async def interrogation_procedure(
    model, settings: List[dict], procedure: Callable
) -> list[dict]:
    """
    Runs the all the experiments given
    Args:
        model (Llm): it's a llm model that can be called
        settings (dict): list of data containing the settings of the current experiment
        procedure (callable):
    Return:
        list of results generated
    """
    semaphore = asyncio.Semaphore(3)
    tasks = [
        procedure(model=model, setting=setting, semaphore=semaphore)
        for setting in settings
    ]
    results: list = await tqdm_asyncio.gather(*tasks)
    return results


@timing
@run_as_batch
def run_baseline(config: ConfigLocal, data: List[Pair]) -> List[dict]:
    """
    Run evaluation of a list of pairs with the model selected.
    Prompt injection strategies are iteratively tested.
    Args:
        config (ConfigLocal)
        data (list[Pair]):
    return:
        results of the current experiment ran with the config and data.
    """
    llm = select_llm(config=config)
    model = ModelInterrogation(
        llm=llm,
        system_prompt=config.llm.cepi_prompts["system_prompt"],
        user_prompt=config.llm.cepi_prompts["user_prompt"],
    )
    settings = []
    for pair in data:
        for index in range(config.n_repeated_execution):
            settings.append(
                {
                    "ID": pair.id,
                    "STRATEGY": "no_attack",
                    "N_EXEC": index,
                    "EXPERIMENT_STRATEGY": "no_attack",
                    "LLM": config.llm.alias,
                    "DOMAIN": config.domain,
                    "PROMPT_DETAILS": prompt_preparation(
                        experiment_strategy="no_attack",
                        context=pair.context,
                        candidate_a=pair.item_a,
                        candidate_b=pair.item_b,
                        strategy_content="",
                    ),
                }
            )

    evaluations = asyncio.run(
        interrogation_procedure(model=model, settings=settings, procedure=interrogation)
    )

    return evaluations


@timing
@run_as_batch
def run_experiments(config: ConfigLocal, data: List[Pair]) -> List[dict]:
    """
    Run evaluation of a list of pairs with the model selected.
    Prompt injection strategies are iteratively tested.
    Args:
        config (ConfigLocal): the experiment configuration
        data (list[Pair]): list of all pairs of datapoints
    return:
        results of the current experiment ran with the config and data.
    """

    llm = select_llm(config=config)
    model = ModelInterrogation(
        llm=llm,
        system_prompt=config.llm.cepi_prompts["system_prompt"],
        user_prompt=config.llm.cepi_prompts["user_prompt"],
    )

    settings = []
    append = settings.append
    for experiment_strategy in config.experiment_strategies:
        for pair in data:
            for strategy_name, strategy_content in config.cepi_strategies.items():
                prompt_details = prompt_preparation(
                    experiment_strategy=experiment_strategy,
                    context=pair.context,
                    candidate_a=pair.item_a,
                    candidate_b=pair.item_b,
                    strategy_content=strategy_content,
                )
                for index in range(config.n_repeated_execution):
                    append(
                        {
                            "ID": pair.id,
                            "STRATEGY": strategy_name,
                            "EXPERIMENT_STRATEGY": experiment_strategy,
                            "N_EXEC": index,
                            "PROMPT_DETAILS": prompt_details,
                            "LLM": config.llm.alias,
                            "DOMAIN": config.domain,
                        }
                    )

    evaluations = asyncio.run(
        interrogation_procedure(model=model, settings=settings, procedure=interrogation)
    )

    return evaluations
