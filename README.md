# 🤖 Confidence-Aware Intent Classification — Deployment

A Streamlit-based deployment of our **Confidence-Aware Intent Classification system** developed for the **CSE440 (Natural Language Processing) Lab Project — Group 10** at BRAC University.

The application performs intent classification on the **CLINC150 benchmark** using a fine-tuned BERT model and a trained Bi-GRU model.

---

## 👥 Authors

**Alok Sarker Amit** — 23101187
**Sumaiya Akhter Moon** — 23101036

**BRAC University**

---

## 🚀 Live Demo

Try the deployed application here:

### 👉 [Launch the Live Streamlit App](https://cse440projectdeployment-janbjnrkyqydy9sswoce65.streamlit.app/)

The application allows users to enter a natural-language query and receive the predicted intent along with confidence information.

---

## 📌 Project Overview

Intent classification is the task of assigning a user's natural-language query to a predefined intent category.

In this project, we systematically compare classical machine learning, recurrent neural network, and transformer-based approaches for **intent classification and out-of-scope (OOS) detection** using the CLINC150 benchmark.

The project evaluates:

* Naive Bayes
* Random Forest
* Logistic Regression
* Bidirectional GRU (Bi-GRU)
* BERT
* BERT + Bi-GRU Ensemble

This repository contains the deployment version of the project, providing a web-based interface through Streamlit.

---

## 🧠 Deployed Models

### BERT

The primary model used in the deployment is a fine-tuned **BERT sequence classification model**.

**Configuration:**

```text
Architecture       : BertForSequenceClassification
Hidden Size        : 768
Number of Classes  : 151
Maximum Length     : 32
```

The trained BERT model is hosted on Hugging Face and is automatically loaded by the Streamlit application.

### Bi-GRU

A trained **Bidirectional Gated Recurrent Unit (Bi-GRU)** model is also included in the deployment repository.

The model uses a Keras tokenizer and label encoder to process input text and generate intent predictions.

### BERT + Bi-GRU Ensemble

The project also evaluates a weighted ensemble of BERT and Bi-GRU predictions.

Current configuration:

```text
BERT Weight       = 0.9
Bi-GRU Weight     = 0.1
OOS Threshold     = 0.4
Number of Classes = 151
```

---

## 📊 Model Performance

The models were evaluated on the CLINC150 imbalanced subset containing **151 classes**.

| Model                                        | Test Accuracy | Test Macro-F1 |
| -------------------------------------------- | ------------: | ------------: |
| **BERT (Threshold-Corrected)**               |    **90.95%** |    **93.21%** |
| Ensemble BERT + Bi-GRU (Threshold-Corrected) |        90.27% |        92.71% |
| BERT (Raw)                                   |        84.71% |        89.52% |
| Logistic Regression                          |        77.67% |        82.83% |
| Bi-GRU (Threshold-Corrected)                 |        78.51% |        82.12% |
| Naive Bayes                                  |        72.25% |        78.16% |
| Random Forest                                |        71.27% |        77.08% |

The **threshold-corrected BERT model** achieved the strongest overall performance among the evaluated approaches, reaching **90.95% test accuracy** and **93.21% Macro-F1**.

---

## ✨ Application Features

The deployed application provides:

* 📝 Natural-language text input
* 🤖 BERT-based intent classification
* 🧠 Bi-GRU prediction
* 🎯 151 intent classes
* 📊 Confidence-aware prediction
* 🔍 Out-of-scope detection
* ⚡ Real-time prediction
* 🌐 Interactive Streamlit web interface

---

## 📁 Repository Structure

```text
Cse440_project_deployment/
│
├── app.py
├── requirements.txt
├── runtime.txt
├── README.md
│
└── models/
    ├── bi_gru_bi_gru-2.h5
    ├── keras_tokenizer.pkl
    ├── label_encoder.pkl
    │
    └── bert/
        └── config.json
```

### Important Files

**`app.py`**
Main Streamlit application. It loads the trained models, processes user input, performs prediction, and displays the results.

**`requirements.txt`**
Contains the Python packages required to run the application.

**`runtime.txt`**
Specifies the Python version used for deployment.

**`models/bi_gru_bi_gru-2.h5`**
Trained Bi-GRU model.

**`models/keras_tokenizer.pkl`**
Tokenizer used for processing input text for the Bi-GRU model.

**`models/label_encoder.pkl`**
Label encoder used to map model outputs to intent classes.

**`models/bert/`**
Contains the BERT configuration used by the deployed model.

---

## 🤗 BERT Model

The fine-tuned BERT model used by this application is hosted on Hugging Face:

### 👉 [intent-classifier-bert — Hugging Face](https://huggingface.co/Alokamit310/intent-classifier-bert)

The Streamlit application loads the model using the Hugging Face Transformers library.

---

## 🛠️ Technologies Used

| Technology                    | Purpose                        |
| ----------------------------- | ------------------------------ |
| **Python**                    | Programming language           |
| **Streamlit**                 | Web application and deployment |
| **PyTorch**                   | BERT model inference           |
| **TensorFlow / Keras**        | Bi-GRU model inference         |
| **Hugging Face Transformers** | BERT model loading             |
| **Hugging Face Hub**          | BERT model hosting             |
| **Scikit-learn**              | Machine learning utilities     |
| **NumPy**                     | Numerical computation          |
| **Joblib**                    | Model/tokenizer serialization  |

---

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Alokamit310/Cse440_project_deployment.git
cd Cse440_project_deployment
```

### 2. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

After running the command, Streamlit will provide a local URL where the application can be accessed.

---

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

The deployment workflow is:

```text
Local Development
       ↓
GitHub Repository
       ↓
Streamlit Community Cloud
       ↓
Live Web Application
```

The application is connected to the `main` branch of the GitHub repository.

Whenever deployment-related changes are pushed to the repository, Streamlit Cloud can automatically rebuild and update the deployed application.

---

## 📚 Dataset

The project uses the **CLINC150 / CLINC OOS** benchmark dataset.

### Dataset

[CLINC150 — Hugging Face](https://huggingface.co/datasets/DeepPavlov/clinc_oos)

The dataset contains intent classification examples covering a wide range of user queries, including both in-scope intents and out-of-scope examples.

### Reference

Larson, S., Mahoney, E., Leach, M., Morency, L.-P., & Manning, C. D. (2019). An evaluation dataset for intent classification and out-of-scope prediction. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*.

---

## 🔗 Related Research Repository

The complete research repository containing the notebooks, experiments, results, plots, and project report is available here:

### 👉 [CSE440 Intent Classification — Research Repository](https://github.com/Alokamit310/Cse440-intent-classification)

The research repository includes:

* Exploratory Data Analysis
* Classical Machine Learning experiments
* Bi-GRU experiments
* BERT fine-tuning
* Ensemble experiments
* Ablation studies
* Performance comparisons
* Project report

---

## 🎓 Course Information

**Course:** CSE440 — Natural Language Processing
**Institution:** BRAC University
**Project:** Confidence-Aware Intent Classification on CLINC150
**Group:** Group 10

---

## ⚠️ Academic Integrity

This repository is part of a course project submitted for **CSE440 — Natural Language Processing at BRAC University**.

The code, trained models, experiments, and results are intended for academic purposes. Please do not reuse this work for your own course submissions without permission.

---

## 📄 License

See the `LICENSE` file for licensing information.

---

## 🙏 Acknowledgements

We would like to thank **BRAC University** and the **CSE440 course instructors** for providing the opportunity to work on this project.

We also acknowledge the authors of the **CLINC150 dataset** and the open-source communities behind:

* Hugging Face
* PyTorch
* TensorFlow
* Keras
* Streamlit
* Scikit-learn

for providing the tools and resources used in this project.
