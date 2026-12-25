# Lending Lens | Explainable Credit Card Default Prediction

Lending Lens uses six months of billing and repayment history to estimate the probability that a credit card customer will default next month. The project compares machine learning and deep learning models and explains individual predictions using SHAP and LIME.

[Explore the web application](https://lending-lens-yy-review.jmyinyin.chatgpt.site)

## Problem statement

Accurately predicting credit card default is challenging due to class imbalance, differences in customer repayment behaviour and the complex relationships between financial variables. Conventional machine learning and deep learning models may achieve high predictive accuracy while failing to identify a substantial proportion of customers who subsequently default. Furthermore, poorly calibrated probabilities and inappropriate classification thresholds can lead to missed defaults or excessive account reviews.

The limited interpretability of complex predictive models also makes it difficult to understand the factors influencing individual predictions. Therefore, this project aims to compare machine learning and deep learning models, evaluate probability calibration and classification thresholds, and integrate explainable artificial intelligence (XAI) and large language models (LLMs) to provide understandable and evidence-based explanations of credit default predictions.

## Research questions

1. Which model best identifies customers at risk of default?
2. How do probability calibration and review thresholds affect prediction quality and workload?
3. Which features influence predictions most, and how closely do SHAP and LIME agree?
4. Can a local language model preserve the probabilities and feature contributions supplied to it?

## Dataset

The [UCI Default of Credit Card Clients dataset](https://doi.org/10.24432/C55S3H) contains **30,000 customers** in Taiwan and **23 predictors** after excluding customer ID. The records cover April to September 2005. The target is `default.payment.next.month`, where 1 indicates default and 0 indicates no default.

| Feature group | Variables |
| --- | --- |
| Credit limit and demographics | `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` |
| Repayment status | `PAY_0`, `PAY_2` to `PAY_6` |
| Monthly bills | `BILL_AMT1` to `BILL_AMT6` |
| Monthly payments | `PAY_AMT1` to `PAY_AMT6` |

Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Methodology

1. **Data preparation.** Check for missing values and duplicate IDs, consolidate uncommon category codes and create 18 features covering payment trends, repayment delays and credit utilisation.
2. **Data splitting.** Use a stratified split with 60% for training, 10% for validation, 10% for calibration and 20% for testing.
3. **Model comparison.** Compare logistic regression, random forest, XGBoost and LightGBM with MLP, Tabular ResNet, FT-Transformer, Temporal CNN and TabNet. Use five-fold cross-validation to tune conventional models and validation average precision to select the final model.
4. **Evaluation.** Calibrate probabilities on the calibration set, select the review threshold that maximises validation F1 and evaluate the model on 6,000 held-out accounts.

## Key results

The **weighted multilayer perceptron (MLP)** achieved the highest average precision on the validation set (0.5521). On the 6,000 test accounts, it achieved a ROC-AUC of **0.7812** and an average precision of **0.5577**. Calibration improved the accuracy of its probability estimates, reducing the Brier score from 0.1790 to 0.1348.

The model flagged an account for review when its estimated default probability reached the threshold. The **23% threshold** gave the highest F1 score on the validation set. The table compares both thresholds on the same test accounts.

| Test result | 50% threshold | 23% threshold |
| --- | ---: | ---: |
| Accounts flagged for review | 679 | 1,881 |
| Defaults detected out of 1,327 | 460 | 854 |
| Recall | 34.66% | 64.36% |
| Precision | 67.75% | 45.40% |
| F1 score | 0.4586 | 0.5324 |

Lowering the threshold flagged **1,202 additional accounts**. Of these, **394 defaulted** the following month and **808 did not**.

## Explainability and language model evaluation

September repayment status (`PAY_0`) had the largest average absolute SHAP contribution across 120 accounts. For the 24 accounts explained by both methods, SHAP and LIME typically shared three of their five leading factors.

In the notebook, Qwen2.5-1.5B-Instruct preserved the supplied probabilities, thresholds, feature names and contribution directions in all 12 tested cases. The website uses fixed templates to generate summaries.

## Web application

The website uses a separately trained version of the same MLP. Its validation results led to a **25% review threshold**. To explore the original experiment above, select **Policy simulator → Colab results**.

The React dashboard supports individual predictions, batch CSV scoring, what-if analysis and policy simulation. The hosted version runs in the browser. The downloadable version uses FastAPI for scoring.

To run the extracted project locally with Python 3.11 or 3.12, open a terminal in the project folder and run the following commands.

```bash
python -m pip install -r requirements.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [Lending Lens](http://127.0.0.1:8000/) in your browser.

## Limitations

The study uses historical data from one population. Its findings may not generalise to current customers. SHAP and LIME describe model behaviour and cannot establish causality. The application is intended for research and portfolio use only.
