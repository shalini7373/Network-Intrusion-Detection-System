\# Network Intrusion Detection System



\## Project Overview



The Network Intrusion Detection System (NIDS) is a machine-learning-based cybersecurity project designed to identify suspicious network activities and detect potential network intrusions.



The system analyzes network traffic records using the NSL-KDD dataset and applies machine learning techniques to classify network activity as normal or suspicious.



It provides a Streamlit dashboard for viewing detection results, evaluating model performance, and comparing detection approaches.



\## Objectives



\- Detect suspicious network traffic using machine learning.

\- Identify potential network attacks.

\- Analyze network traffic datasets.

\- Compare rule-based detection with machine learning.

\- Display detection results through an interactive dashboard.

\- Evaluate model performance using standard metrics.



\## Technologies Used



\- Python

\- Streamlit

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- Joblib

\- NSL-KDD Dataset



\## Project Structure



```text

Network\_Intrusion\_Detection/

│

├── models/

│   ├── Datasets/

│   │   ├── app.py

│   │   ├── check\_data.py

│   │   ├── verify\_preprocessing.py

│   │   ├── KDDTrain+.txt

│   │   ├── KDDTest+.txt

│   │   └── models/

│   │

│   ├── intrusion\_model.pkl

│   ├── intrusion\_model\_streamlit.pkl

│   └── models/

│

├── compare\_models.py

├── comparison\_graph.png

├── comparison\_report.csv

├── detection.py

├── train\_model.py

├── requirements.txt

└── README.md

```



\## Dataset



This project uses the NSL-KDD dataset.



\- KDDTrain+: Training dataset.

\- KDDTest+: Testing dataset.



The dataset contains network connection records representing normal traffic and different categories of attacks.



\## Algorithms and Detection Methods



\### 1. Rule-Based Detection



Uses predefined conditions and rules to identify suspicious network activities.



\### 2. Machine Learning Detection



Uses a trained machine learning model to classify network traffic and identify potential intrusions.



\## Model Performance



The following results were obtained during project testing:



| Metric | Rule-Based | Machine Learning |

|---|---:|---:|

| Accuracy | 53.11% | 77.68% |

| Precision | 96.31% | 96.83% |

| Recall | 18.32% | 62.85% |

| F1-Score | 30.78% | 76.22% |



The machine learning model achieved better overall performance than the rule-based approach in the recorded evaluation.



\## Installation and Execution



\### Step 1: Clone the repository



```bash

git clone https://github.com/shalini7373/Network-Intrusion-Detection-System.git

```



\### Step 2: Open the project folder



```bash

cd Network-Intrusion-Detection-System

```



\### Step 3: Install dependencies



```bash

pip install -r requirements.txt

```



\### Step 4: Run the Streamlit application



```bash

python -m streamlit run models/Datasets/app.py

```



\### Step 5: Open the dashboard



Open the following address in your browser:



```text

http://localhost:8501

```



\## Testing and Verification



The project includes:



\- Dataset validation.

\- Preprocessing verification.

\- Model training and evaluation.

\- Rule-based and machine learning comparison.

\- Interactive dashboard testing.



\## Limitations



\- The current implementation analyzes an offline network traffic dataset.

\- It does not perform live packet capture.

\- It does not automatically block suspicious network traffic.

\- Detection results depend on the dataset and trained model.



\## Future Enhancements



\- Live network traffic monitoring.

\- Real-time intrusion alerts.

\- Additional machine learning algorithms.

\- Improved detection of previously unseen attacks.

\- Integration with security monitoring platforms.



\## Author



\*\*Shalini Kambhampati\*\*



GitHub: https://github.com/shalini7373



\## Disclaimer



This project is developed for educational and cybersecurity learning purposes. Detection results should be reviewed before taking security actions.



