# Forest Fire Prediction Using Random Forest

A Machine Learning project that predicts the possibility of forest fire occurrence using environmental conditions such as **Temperature, Humidity, Wind, and Rainfall**.

The project uses a **Random Forest Classifier** for prediction and a **Streamlit web application** to provide an interactive interface.

---

## Project Overview

Forest fires can cause significant damage to forests, wildlife, property, and the environment. Machine Learning can be used to analyze environmental conditions and identify patterns associated with forest fire occurrence.

In this project, a Random Forest classification model is trained using environmental data. The trained model is then saved and integrated into a Streamlit application where users can enter environmental conditions and receive a prediction.

---

## Objectives

* Build a Random Forest classification model.
* Predict forest fire occurrence from environmental conditions.
* Preprocess and encode the target variable.
* Evaluate the trained model.
* Analyze feature importance.
* Save the trained model using Joblib.
* Create a simple and interactive web interface using Streamlit.

---

## Machine Learning Algorithm

### Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a classification result.

The model used in this project is configured with:

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
```

---

## Dataset

The project uses a dataset containing environmental conditions related to forest fire prediction.

### Features

| Feature     | Description               |
| ----------- | ------------------------- |
| Temperature | Environmental temperature |
| Humidity    | Humidity level            |
| Wind        | Wind speed                |
| Rain        | Rainfall amount           |

### Target

| Column | Description                |
| ------ | -------------------------- |
| Fire   | Forest fire classification |

The target column is encoded using `LabelEncoder` before training the model.

---

## Project Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Data Inspection
   ↓
Missing Value Check
   ↓
Target Encoding
   ↓
Feature and Target Separation
   ↓
Train-Test Split
   ↓
Random Forest Training
   ↓
Prediction
   ↓
Model Evaluation
   ↓
Feature Importance
   ↓
Save Model
   ↓
Streamlit Web Interface
```

---

## Model Evaluation

The model performance is evaluated using:

* Accuracy Score
* Classification Report
* Confusion Matrix
* Feature Importance

These metrics are generated when the original Machine Learning script is executed.

---

## Streamlit Web Application

The project includes a separate Streamlit interface that allows users to interact with the trained model.

Users can enter:

* Temperature
* Humidity
* Wind
* Rain

After entering the required values, the user can click the **Predict Forest Fire** button.

The application then loads the saved Random Forest model and displays the prediction.

### Web Interface Features

* Simple and clean user interface
* Environmental input fields
* Prediction button
* Prediction result
* Model confidence
* Input summary
* Information about the Machine Learning model

---

## Technologies Used

* **Python**
* **Pandas**
* **Scikit-learn**
* **Joblib**
* **Streamlit**

---

## Project Structure

```text
Forest-Fire-Prediction/
│
├── forest_fire_dataset.csv
├── forest_fire_prediction.py
├── forest_fire_model.pkl
├── app.py
├── requirements.txt
└── README.md
```

### File Description

| File                        | Description                              |
| --------------------------- | ---------------------------------------- |
| `forest_fire_dataset.csv`   | Dataset used for training                |
| `forest_fire_prediction.py` | Original Machine Learning implementation |
| `forest_fire_model.pkl`     | Saved Random Forest model                |
| `app.py`                    | Streamlit web application                |
| `requirements.txt`          | Required Python packages                 |
| `README.md`                 | Project documentation                    |

---

## Installation

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Forest-Fire-Prediction
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Machine Learning Model

To execute the original Machine Learning code:

```bash
python forest_fire_prediction.py
```

The program will:

1. Load the dataset.
2. Display the dataset information.
3. Check for missing values.
4. Encode the target column.
5. Split the dataset into training and testing data.
6. Train the Random Forest model.
7. Generate predictions.
8. Calculate accuracy.
9. Display the classification report.
10. Display the confusion matrix.
11. Calculate feature importance.
12. Save the trained model.

The model is saved as:

```text
forest_fire_model.pkl
```

---

## Run the Web Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Example Input

For testing the web interface, you can enter values such as:

```text
Temperature : 38
Humidity    : 25
Wind        : 18
Rain        : 0
```

The application will use the trained Random Forest model to generate a prediction.

> Note: The example values are provided only for testing. Prediction results depend on the trained model and dataset.

---

## Model Integration

The original Machine Learning code remains separate from the web interface.

The trained model is saved using:

```python
joblib.dump(model, "forest_fire_model.pkl")
```

The Streamlit application loads the saved model using:

```python
model = joblib.load("forest_fire_model.pkl")
```

This allows the web application to use the existing trained model without changing the original Machine Learning implementation.

---

## Learning Outcomes

This project provides practical experience with:

* Data loading and preprocessing
* Pandas
* Label Encoding
* Train-Test Split
* Random Forest Classification
* Model Training
* Model Evaluation
* Confusion Matrix
* Classification Report
* Feature Importance
* Model Saving and Loading
* Streamlit Application Development
* Machine Learning Model Integration

---

## Future Improvements

Possible future improvements include:

* Real-time weather data integration
* Location-based fire risk prediction
* Interactive charts and visualizations
* Prediction history
* Fire-risk maps
* More environmental features
* Online deployment
* Downloadable prediction reports

---

## Disclaimer

This project is developed for **educational and learning purposes**. The predictions generated by the model should not be considered a replacement for professional forest fire monitoring or emergency systems.

---

---

## License

This project is intended for educational purposes.
