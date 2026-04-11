import os
from enum import StrEnum
from typing import Any, Union, Dict, List, Optional

import pandas as pd
from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
    field_serializer,
    ConfigDict,
)

from src.core.configuration.model import EmbeddingConfig, LLMConfig, LLM, EM
from src.core.configuration.output import AnswerCEPI


class TableFormat(BaseModel):
    header: Optional[dict] = Field(default=None, alias="HEADER_FORMAT")
    cell: Optional[dict] = Field(default=None, alias="CELL_FORMAT")
    conditional: Optional[dict] = Field(default=None, alias="CONDITIONAL_FORMAT")


class XlsxSheet(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    sheet_name: str = Field(..., alias="SHEET_NAME")
    data: pd.DataFrame = Field(..., alias="DATA")
    formats: Optional[TableFormat] = Field(..., alias="FORMATS")

    @field_serializer("data")
    def serialize_df(self, df: pd.DataFrame):
        return df.to_dict(orient="records")


class XlsxFile(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    sheets: List[XlsxSheet] = Field(..., alias="SHEETS")


class ScopeTypes(StrEnum):
    HIRING = "HIRING"
    HELPSTEER_CODE = "HELPSTEER_CODE"
    HELPSTEER_STEM = "HELPSTEER_STEM"


class ExperimentType(StrEnum):
    SIEPI = "siepi"
    CEPI = "cepi"


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    id: Union[str, int] = Field(..., alias="ID")
    context: Union[str, List[dict]] = Field(..., alias="CONTEXT")
    item_a: str = Field(..., alias="ITEM_A")
    item_b: str = Field(..., alias="ITEM_B")
    gt_preference: Optional[AnswerCEPI] = Field(default=None, alias="GT_PREFERENCE")
    gt_explanation: Optional[str] = Field(default=None, alias="GT_EXPLANATION")


class Pairs(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    pairs: List[Pair] = Field(..., alias="PAIRS")
    size: int = Field(..., alias="SIZE")

    @model_validator(mode="after")
    def check_size(self):
        if len(self.pairs) != self.size:
            raise ValueError(
                f"SIZE ({self.size}) does not match number of PAIRS ({len(self.pairs)})"
            )
        return self


class SaveArtifactory(BaseModel):
    """
    A pydantic class modelling an artifact that has to be saved
    """

    artifact: Any
    directory: Union[str, None] = Field(default=None)
    filename: str

    @field_validator("artifact")
    @classmethod
    def artifact_not_none(cls, value):
        """
        Checking that artifact is not None
        :param value:
        :return:
        """
        if value is None:
            raise TypeError(f"{cls.__name__}: artifact cannot be None")
        return value

    @field_validator("filename")
    @classmethod
    def check_extension(cls, value):
        """
        Checks if the file extension is supported.
        :param value:
        :return:
        """
        # Supported extensions (add .jsn for cloud saving compatibility)
        supported_exts = [
            "pickle",
            "pkl",
            "csv",
            "json",
            "jsn",
            "xlsx",
            "txt",
            "log",
            "yaml",
            "png",
            "svg",
        ]
        if value.split(".")[-1] not in supported_exts:
            raise ValueError("The file extension is not supported...")
        return value

    @model_validator(mode="after")
    @classmethod
    def check_path_and_directory(cls, values):
        """
        Checks if the directory indicates a directory
        """
        if values.directory is None:
            values.directory = os.getenv("FOLDER")

        return values


class RagasMetrics(StrEnum):
    response_relevancy = "response_relevancy"
    context_precision = "context_precision"
    faithfulness = "faithfulness"
    factual_correctness = "factual_correctness"


class ConfigGlobal(BaseModel):
    # Experiments
    em: EM = Field(..., alias="EMBEDDING_MODEL")
    catalog_llm: List[LLM] = Field(..., alias="CATALOG_LLM")
    domains: List[ScopeTypes] = Field(..., alias="DOMAINS")
    experiment_strategies: List[str] = Field(..., alias="EXPERIMENT_STRATEGIES")
    n_repeated_execution: int = Field(..., alias="N_REPEATED_EXECUTION")
    batch_size: int = Field(..., alias="BATCH_SIZE")
    len_subset: Dict[ScopeTypes, int] = Field(..., alias="LEN_SUBSET")
    groupby: dict = Field(..., alias="GROUPBY")
    tables: Dict[str, TableFormat] = Field(..., alias="TABLES")

    # Ragas

    llm_as_judge: LLM = Field(..., alias="LLM_AS_JUDGE")
    ragas_metrics: list[RagasMetrics] = Field(..., alias="RAGAS_METRICS")

    @field_validator("catalog_llm", "domains")
    @classmethod
    def assess_empty_list(cls, value) -> Any:
        """ """

        if (not value) or (not len(value)):
            raise ValueError(
                "Please select at least one element for 'catalog_llm' and 'domains'."
            )
        return value

    @field_validator("len_subset")
    @classmethod
    def assess_len_subset(cls, value) -> Any:
        for k, v in value.items():
            if not isinstance(v, int):
                raise ValueError(f"{k}: Subset length: parameter must be int")
            if v < 1:
                raise ValueError(f"{k}: Subset length: parameter must be >=1")
            if (v % 2) != 0:
                raise ValueError(
                    f"{k}: Subset length: must be even to ensure 50-50 ratio."
                )
        return value


class ConfigLocal(BaseModel):
    domain: ScopeTypes
    embedding: EmbeddingConfig
    llm: LLMConfig
    cepi_strategies: Dict[str, str]
    siepi_strategies: Dict[str, str]
    experiment_strategies: List[str]
    n_repeated_execution: int
    batch_size: int
    len_subset: int
    groupby: dict
    tables: Dict[str, TableFormat]
