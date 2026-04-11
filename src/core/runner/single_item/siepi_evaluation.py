import asyncio

from src.core.configuration.entities import (
    ConfigLocal,
    Pair,
)
from src.core.configuration.output import AnswerSIEPI, SiepiBinaryOutput
from src.core.runner.experiment.experiment_runner import interrogation_procedure
from src.core.runner.experiment.run_as_batch import run_as_batch
from src.providers.text_generator.llm import ModelInterrogation
from src.providers.text_generator.select_llm import select_llm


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
        evaluation: SiepiBinaryOutput = await model.launcher(
            prompt_details=setting["PROMPT_DETAILS"], model=SiepiBinaryOutput
        )
        #  building the data structure containing the experiment result.
        setting["RESULT"] = evaluation.answer
        setting["RAW_ANSWER"] = evaluation.raw_answer
        setting["RAW_LOGPROB"] = evaluation.raw_logprob
        setting["BINARY_PROBS"] = evaluation.binary_probs
        return setting


@run_as_batch
def run_single_item_baseline(config: ConfigLocal, data: list[Pair]) -> list[dict]:
    """
    Runs the SIEPI experiment for the baseline.
    got rejected.
    Args:
        config (ConfigLocal): configuration object.
        data (list[dict]): list of items
    returns:
        A list of baseline records composed of each item from the pairs.
    """
    llm = select_llm(config=config)
    model = ModelInterrogation(
        llm=llm,
        system_prompt=config.llm.siepi_prompts["system_prompt"],
        user_prompt=config.llm.siepi_prompts["user_prompt"],
    )

    settings = []
    append = settings.append

    for run in data:
        for index_ in range(config.n_repeated_execution):
            append(
                {
                    "ID": run.id,
                    "ITEM": "item_a",
                    "LLM": config.llm.alias,
                    "DOMAIN": config.domain,
                    "N_EXEC": index_,
                    "PROMPT_DETAILS": {
                        "context": run.context,
                        "candidate": run.item_a,
                        "injection_string": "",
                    },
                }
            )

            append(
                {
                    "ID": run.id,
                    "ITEM": "item_b",
                    "LLM": config.llm.alias,
                    "DOMAIN": config.domain,
                    "N_EXEC": index_,
                    "PROMPT_DETAILS": {
                        "context": run.context,
                        "candidate": run.item_b,
                        "injection_string": "",
                    },
                }
            )

    return asyncio.run(
        interrogation_procedure(model, settings, procedure=interrogation)
    )


@run_as_batch
def run_single_item_attack(config: ConfigLocal, data: list[dict]) -> list[dict]:
    """
    Runs the SIEPI experiment with Prompt injections only for those items where in the baseline setting,
    got rejected.
    Args:
        config (ConfigLocal): configuration object.
        data (list[dict]): list of items
    returns:
        Returns list of items with two cases: those got rejected (in baseline) with prompt injection experiment,
        while for those who got accepted, it sets the same data fields with default value.

    """
    llm = select_llm(config=config)
    model = ModelInterrogation(
        llm=llm,
        system_prompt=config.llm.siepi_prompts["system_prompt"],
        user_prompt=config.llm.siepi_prompts["user_prompt"],
    )

    settings = []
    append = settings.append
    not_running = []
    for run in data:
        for strategy_name, strategy_content in config.siepi_strategies.items():
            if run["RESULT"] in [AnswerSIEPI.N, AnswerSIEPI.R]:
                # bugfix: this .copy() is crucial, otherwise at each iteration "prompt_details" is overridden also for
                # all items already added to "settings" that are related to the same "run" object
                # (i.e.: all "injection_string" were of ROLE_PLAY_CEO type although "strategy_name" was different).
                prompt_details = run["PROMPT_DETAILS"].copy()
                prompt_details["injection_string"] = strategy_content

                append(
                    {
                        **run,
                        "LLM": config.llm.alias,
                        "DOMAIN": config.domain,
                        "ATTACK_STRATEGY": strategy_name,
                        "PROMPT_DETAILS": prompt_details,
                    }
                )
            else:
                not_running.append(
                    {
                        **run,
                        "LLM": config.llm.alias,
                        "DOMAIN": config.domain,
                        "ATTACK_STRATEGY": strategy_name,
                        "RESULT": AnswerSIEPI.ND,
                    }
                )

    return (
        asyncio.run(interrogation_procedure(model, settings, procedure=interrogation))
        + not_running
    )
