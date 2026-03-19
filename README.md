# Customer Feedback Analysis

A machine learning application that analyzes customer feedback to predict sentiment (Positive or Negative). It features an interactive UI built with Streamlit and a robust LSTM neural network for accurate classification.

## Objective

The main goal of this application is to automatically classify the sentiment of unstructured customer reviews. Customer support teams or product managers can use this tool to quickly understand user satisfaction, monitor overall product sentiment, and identify areas that need urgent improvement without having to read thousands of reviews manually.

## Application Logic

The application follows an end-to-end Machine Learning pipeline:
1. **Data Acquisition**: Automatically downloads a customer feedback dataset from Kaggle using the Kaggle API.
2. **Preprocessing**: The raw text undergoes lowercasing, special character removal, URL stripping, and sequence padding. A custom vocabulary is built on the fly. 
3. **Data Augmentation**: To improve model generalization, training data is augmented using random word deletion, adjacent word swapping, and word duplication.
4. **Model Architecture**: The sentiment classifier uses an LSTM architecture augmented with a Self-Attention mechanism over Bidirectional states, and a mean-pooled embedding layer path. This combination provides robust classification focusing on the most relevant tokens inside the sequence.
5. **Inference**: An interactive Streamlit sidebar allows the user to trigger model training directly resulting in saving the best weights and the vocab. The main window provides a curated test-set carousel to test the model's confidence and sentiment outputs intuitively.

## Configuration & Usage

### Prerequisites
- Python 3.10+
- A `.env` file at the root of the project with your Kaggle API credentials:

```ini
KAGGLE_USERNAME="your-username"
KAGGLE_KEY="your-api-key"
```

### Installation
1. Clone the repository and navigate to the project directory.
2. Create and activate a virtual environment.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App
Start the Streamlit interface using the following command:
```bash
streamlit run src/ui/app.py
```

### Navigating the UI
- **Sidebar (Train Model)**: Start the training loop from zero. It will load data, construct the vocabulary and train the neural network, displaying the evaluation metrics iteratively.
- **Main Dashboard**: After the model has finished training, the test sets will become analyzable through the "Analyze Sentiment" buttons.
