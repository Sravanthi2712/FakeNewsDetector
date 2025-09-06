import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import string
import pickle

# --- Step 1: Data Collection and Merging ---
# Assuming 'Fake.csv' and 'True.csv' are in the same directory
try:
    df_fake = pd.read_csv("Fake.csv")
    df_true = pd.read_csv("True.csv")
except FileNotFoundError:
    print("Dataset files not found. Please download them from Kaggle.")
    print("Example: 'https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets'")
    exit()

df_fake['is_fake'] = 1
df_true['is_fake'] = 0

df = pd.concat([df_fake, df_true])

# --- Step 2: Data Preprocessing ---
df['text'] = df['title'] + " " + df['text']
df = df.drop(['title', 'subject', 'date'], axis=1)

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub('\[.*?\] |\\W|https?://\\S+|www\\.\\S+|<.*?>+|\\n', ' ', text)
    text = "".join([char for char in text if char not in string.punctuation])
    text = re.sub('\s+', ' ', text).strip()
    return text

df['text'] = df['text'].apply(preprocess_text)

# --- Step 3: Feature Extraction and Model Training ---
X = df['text']
y = df['is_fake']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
Xv_train = vectorizer.fit_transform(X_train)
Xv_test = vectorizer.transform(X_test)

# Using PassiveAggressiveClassifier - A powerful and fast alternative
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(Xv_train, y_train)

# --- Step 4: Model Evaluation ---
y_pred = model.predict(Xv_test)

print("--- Model Performance Metrics ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Display the confusion matrix for a more detailed view
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print("Predicted:   Real (0)  |  Fake (1)")
print("Actual Real:", cm[0])
print("Actual Fake:", cm[1])


# --- Step 5: Saving the Model and Vectorizer ---
with open('model/model.pkl', 'wb') as model_file:
    pickle.dump(model, model_file)

with open('model/vectorizer.pkl', 'wb') as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("\nModel and vectorizer saved successfully!")