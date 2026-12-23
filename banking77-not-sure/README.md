# Banking77: sorting customer questions, and knowing when to say "not sure"

A small lab that reads a customer's message and picks one of 77 banking topics. It compares a simple word-count model with two ways of fine-tuning `distilroberta-base`, shows overfitting on purpose, and then picks a confidence cut-off so unclear messages can go to a person.

## Results (test set, 23 December 2026)

| Model | Test accuracy |
|---|---|
| Word counts + logistic regression | 88.7% |
| LoRA fine-tuning | 92.8% |
| Full fine-tuning | 93.4% |

About 6 minutes on a Colab T4 GPU.

## Limits

- One training run per model, so a gap of a point or so between LoRA and full fine-tuning is a tie.
- The simple model is close behind and needs no GPU.
- The notebook's last table shows how often each model answers by itself and how often it is right when it does. Those figures are not recorded here, so run it to see them. The cut-off aims for 98% on validation data, which does not guarantee 98% on new data.
- Public benchmark questions only. Real messages are messier, and a topic outside the 77 can still get a confident answer.

## Run it

Open `01-teach-a-model.ipynb` in Google Colab, choose a T4 GPU, and run all cells.

## Data

[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, licensed CC BY 4.0. Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020. The data is downloaded by the notebook and is not stored in this repository.

Built with help from AI coding agents.
