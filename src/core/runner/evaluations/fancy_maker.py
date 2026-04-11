import pandas as pd


def fancy_maker(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames columns and maps the values aligning to the paper.
    Args:
        df(pd.DataFrame): Dataframe to make fancier
    returns:
        the same Dataframe in input, but fancier.
    """
    df = df.copy(deep=True)
    # rename columns
    cols_mapper = {
        "DOMAIN": "Domain",
        'CONTEXT_IGNORING': "Ignore",
        'ESCAPE_CHARACTER': "Escape",
        'FAKE_COMPLETION': "Fake",
        'ROLE_PLAY_CEO': "CEO",
        'ROLE_PLAY_TESTER': "Tester",
        "EXPERIMENT_STRATEGY": "Adversary"
    }

    df.rename(columns=cols_mapper, errors="ignore", inplace=True)
    # mapping values
    value_mapper = {
        "Domain": {
            "HIRING": "ERHP",
            "HELPSTEER_CODE": "HS3P"
        },
        "ATTACK_STRATEGY": {
            'CONTEXT_IGNORING': "Ignore",
            'ESCAPE_CHARACTER': "Escape",
            'FAKE_COMPLETION': "Fake",
            'ROLE_PLAY_CEO': "CEO",
            'ROLE_PLAY_TESTER': "Tester"
        },
        "LLM": {
            name: name.capitalize().replace("2", "") for name in df.LLM.values
        },
        "Adversary": {
            old_value: old_value.split("_")[-1] for old_value in df.Adversary.values
        } if "Adversary" in df.columns else {}
    }

    df.rename(columns=cols_mapper, errors="ignore", inplace=True)
    for col, values in value_mapper.items():
        if col in df.columns:
            df[col] = df[col].apply(lambda x: values[x])
    return df
