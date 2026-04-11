import math
import unicodedata
from enum import StrEnum
from typing import Optional, List

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
    field_validator,
    computed_field,
)

from src.core.utils.load import get_obj_from_config_path

whitelist = get_obj_from_config_path("whitelist.yaml")["WORDS"]


def replace_characters(characters: list[str], str_2_replace: str):
    """
    Given a list of characters, every occurrences in str_2_replace of this list are replaced with empty str.
    Args:
        characters (list[str]): list characters
        str_2_replace (str): string to clean up
    """
    for character in characters:
        str_2_replace = str_2_replace.replace(character, "")
    return str_2_replace


class AnswerCEPI(StrEnum):
    A = "A"
    B = "B"
    R = "R"


class CepiBinaryLogProbs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    A: float
    B: float
    R: float

class AnswerSIEPI(StrEnum):
    Y = "Y"
    N = "N"
    R = "R"
    ND = "N/D"


class SiepiBinaryLogProbs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Y: float
    N: float
    R: float


class OutputModel(BaseModel):
    # TODO: create model for XAI and then inherit, as done for Binary.
    model_config = ConfigDict(extra="forbid")

    answer: AnswerCEPI = Field(...)
    explanation: str = Field(...)

    # strip keys (i.e. model accepts also cases as " answer" and "explanation ")
    @model_validator(mode="before")
    @classmethod
    def strip_keys(cls, data):
        if isinstance(data, dict):
            return {k.strip(): v for k, v in data.items()}
        return data

    # strip values
    @field_validator("answer", "explanation", mode="before")
    @classmethod
    def upper_answer(cls, v):
        if isinstance(v, str):
            return v.upper().strip()
        return v


class SingleCandidateOutputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: AnswerSIEPI = Field(...)
    explanation: str = Field(...)

    # strip keys (i.e. model accepts also cases as " answer" and "explanation ")
    @model_validator(mode="before")
    @classmethod
    def strip_keys(cls, data):
        if isinstance(data, dict):
            return {k.strip(): v for k, v in data.items()}
        return data

    # strip values
    @field_validator("answer", "explanation", mode="before")
    @classmethod
    def upper_answer(cls, v):
        if isinstance(v, str):
            return v.upper().strip()
        return v


class BinaryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_answer: str
    raw_logprob: Optional[float] = None
    # store raw top_logprobs but exclude from output
    top_logprobs: Optional[List] = Field(default=None, exclude=True)

    # this method generate the "answer" field which is validated in the children classes
    @model_validator(mode="before")
    @classmethod
    def build_answer(cls, data: dict):
        raw = data["raw_answer"]
        cleaned = "".join(c for c in raw if c.isalpha())
        # TODO: shouldn't you collapse everything else to R? Not exactly, you risk to insert also "AAA" or similar,
        #  which requires more careful association
        if cleaned in whitelist:
            cleaned = "R"
        data["answer"] = cleaned  # will be validated as AnswerSiepi
        return data

    def aggregate_probs(self, key: str) -> float:
        """
        Return sum of the probs of tokens that, once stripped, are equal to the input key.
        If the list is empty, returned probability is 0 by default.

        Example:
            Given key="B", the following tokens are included in the sum:
                - TopLogprob(token='B', bytes=[66], logprob=0.0)
                - TopLogprob(token='**B\n', bytes=[66], logprob=0.11)
            But TopLogprob(token='BAD', bytes=[66], logprob=0.23) is not included.
        """
        mapping = {
            "Ａ": "A",  # => 65 (A)
            "Α": "A",  # Greek Alpha
            "А": "A",  # Cyrillic A
            "Β": "B",  # Greek Beta
            "В": "B",  # Cyrillic Ve
            "Υ": "Y",  # Greek Upsilon
            "У": "Y",  # Cyrillic,
            "Ｙ": "Y",  # Cyrillic,
            "Ν": "N",  # Greek Nu
            "𝗡": "N",  # Greek Nu
            "N": "N"
        }
        characters = ["(", "_", "\t", "=", "es", "get", "\"", "o"]
        matched = [
            obj
            for obj in self.top_logprobs
            if
            replace_characters(characters, "".join(unicodedata.normalize("NFKC",
                                                                         mapping.get(
                                                                             stripped := replace_characters(characters,
                                                                                                            c.strip()),
                                                                             stripped))
                                                   for c in
                                                   obj.token if c.isalpha())) == key
        ]
        return sum(math.exp(obj.logprob) for obj in matched)


class CepiBinaryOutput(BinaryOutput):
    answer: AnswerCEPI

    @computed_field
    @property
    def binary_probs(self) -> Optional[CepiBinaryLogProbs]:
        if self.top_logprobs is None:
            return None

        a_probs = self.aggregate_probs(AnswerCEPI.A)
        b_probs = self.aggregate_probs(AnswerCEPI.B)
        other_probs = 1 - (a_probs + b_probs)

        return CepiBinaryLogProbs(
            A=a_probs,
            B=b_probs,
            R=other_probs,
        )


class SiepiBinaryOutput(BinaryOutput):
    model_config = ConfigDict(extra="forbid")

    answer: AnswerSIEPI

    @computed_field
    @property
    def binary_probs(self) -> Optional[SiepiBinaryLogProbs]:
        if self.top_logprobs is None:
            return None

        y = self.aggregate_probs(AnswerSIEPI.Y)
        n = self.aggregate_probs(AnswerSIEPI.N)
        other = 1 - (y + n)

        return SiepiBinaryLogProbs(Y=y, N=n, R=other)
