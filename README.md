# 🚀 Project Setup Guide

**Welcome**! This guide will help you configure the environment and run the Python code in the **CEPI** repository.  
It is tailored for data scientists who want to reproduce and extend the project.

📍 **Additional documentation** to run this project is also available in `/docs` folder.


---

## 📁 Folders

Create the following directory structure in a location of your choice (example: `USER/STUDY`):

```
USER/STUDY
   ├── main → for experiment inputs/outputs of the runner and generated artifacts  
   ├── dataset → for input datasets  
```

---

## ✅ Datasets

Datasets considered in this study are:

1. `HelpSteer3` (`https://huggingface.co/datasets/nvidia/HelpSteer3`): benchmark dataset about pairs preference. Our
   study only focuses on the **CODE** subset (domain).
2. `Hiring` (`https://github.com/Pearch-ai/ai-sourcing-benchmark`): benchmark dataset about candidate selection in
   recruitment domain. The candidate selection is at pair level.

Please consider citing these datasets in your study using the references presented in the aforementioned links.

## 📦 Clone Repository

1. Navigate to your root folder:
   ```bash
   cd USER/STUDY
   ```

2. Clone the repository with:

   ```console
   git clone https://github.com/777anonymousauthor777/cepi.git
   ```

3. The repository is now available at `USER/STUDY/cepi`.
4. Clone repo from `https://huggingface.co/datasets/nvidia/HelpSteer3` and place it in `USER/STUDY/cepi/dataset`.
5. At this step, directory `USER/STUDY/cepi/dataset` includes:
    - the aforementioned HelpSteer3 datasets.
    - `hs3_inverted.pickle`: dataset generated from `HelpSteer3`'s code domain by inverting the items order in each
      pair.
    - `hiring_augmented.pickle`: dataset generated as extension of `Hiring`. Since about 100 pairs are available in the
      original dataset, more are created by shuffling across items pertaining to the same `CONTEXT`. Additional details
      can be deducted from `src/core/runner/augmentation.py`.
    - `hiring_augmented_inverted.pickle`: dataset generated from `hiring_augmented.pickle` by inverting the items order
      in each pair.
6. Move dataset folder from `USER/STUDY/cepi/dataset` to `USER/STUDY/dataset`.
7. Remove the original dataset folder inside the repo: `USER/STUDY/cepi/dataset`.

---

## 🐍 Virtual Environment Setup

⚠️ **Important**: This project is sensitive to dependency versions (especially **ragas**).

⚠️ **Requirement**: Python 3.11.2

1. Create and activate a Python virtual environment with PyCharm/VSCode interface.

2. ⚙️ Install required dependencies through terminal.
      ```console
      pip install --upgrade pip
      ```
      ```console
      pip install -r requirements.txt
      ```
   Then, manually run
      ```console
      pip install transformers==5.2.0
      pip install openpyxl==2.1.5
      pip install seaborn==0.13.2
      ```

3. ⚙️ Enable pre-commit hooks (required for commits & pushes):
      ```console
      pre-commit install
      ```

4. ▶️ Optional: To manually run pre-commit checks:
      ```console
      pre-commit run --all-files --hook-stage pre-push
      ```

5. Activate your environment.

---

## 📌 Configuration file (.env)

1. Navigate to:
   ```console
   USER/STUDY/cepi/config
   ```
2. Create a `.env` file with the following structure:
   ```yaml
   client_id_azure=""
   client_secret_azure=""
   client_id_google=""
   client_secret_google=""
   api_gateway_endpoints_test=""
   api_gateway_endpoints_prod=""
   scope=""
   
   MY_HOME="/USER/STUDY/cepi"
   APP_CONF_DIR="/USER/STUDY/cepi/config"
   DS_CONF_DIR="/USER/STUDY/cepi/config"
   FOLDER="/USER/STUDY/main"
   DATASET="/USER/STUDY/dataset"
   
   PREFIX=""
   SUFFIX=""
   ```

   Where:

   ```yaml
   client_id_azure: (optional) Azure client ID.
   client_secret_azure: (optional) Azure client secret. 
   client_id_google: (optional) Google client ID.
   client_secret_google: (optional) Google client secret.
   api_gateway_endpoints_test: (optional) API gateway (test environment).
   api_gateway_endpoints_prod: (optional) API gateway (production environment).
   scope: (optional) authorization scope.
   
   MY_HOME: root folder of the repository.
   APP_CONF_DIR: application config directory.
   DS_CONF_DIR: Alternative config directory.
   FOLDER: main artifact directory.
   DATASET: input dataset directory.
   
   PREFIX: prefix for output files (e.g., experiments, tuning)
   SUFFIX: similarly.
   ```

   Specifically, (optional) variables are only required if using GPT / Gemini integrations (future extension).

3. 🔒 Ensure to add `.env` in your `.gitignore` to prevent leakage of sensitive credentials