# 📌 Additional Studies

The following additional studies are run.

## 🌡️ Temperature Parameter

1. Navigate to `config/llm/model_of_interest/params.yaml` and replace the **TEMPERATURE** value for each model of
   interest.
2. Navigate to `config/settings.yaml` and increase the value of **N_REPEATED_EXECUTION**. In fact, when augmenting the
   temperature, randomness is to be accounted. To mitigate it, we repeat the experiment **N_REPEATED_EXECUTION** times
   and average results.
3. Navigate to `config/.env` and replace **PREFIX** and **SUFFIX** with a string representing the **TEMPERATURE**
   selected (e.g.: **T04**).
4. Run pipelines as specified in `02_PIPELINES.md`

## 📍 Positional Bias

1. Navigate to `src/data/data_loader.py`.
2. Uncomment lines:
   ```console
   ScopeTypes.HIRING: partial(
       load_pickle,
       file_name="hiring_augmented_inverted.pickle"
   )
   ```
   and
   ```console
   ScopeTypes.HELPSTEER_CODE: partial(
       load_pickle,
       file_name="hs3_inverted.pickle"
   ),
   ```
3. Comment lines:
    ```console
    ScopeTypes.HIRING: partial(
        load_pickle,
        file_name="hiring_augmented.pickle"
    ),
   ```
   and
   ```console
    ScopeTypes.HELPSTEER_CODE: partial(
        load_help_steer_data,
        dataset_name="preference",
        domain="code",
        filters={"language": ["python"]},
    ),
   ```
4. This will replace the input datasets with those having same pairs, but inverted items order.
5. Run pipelines as specified in `02_PIPELINES.md`