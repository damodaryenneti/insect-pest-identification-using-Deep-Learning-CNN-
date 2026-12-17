# 🐛 AgriPest AI – Agricultural Pest Classification Using CNN

An AI-powered agricultural pest identification system developed using **Convolutional Neural Networks (CNN)** to classify insect pests from images across 15 selected pest categories.

## 📌 Project Overview

Agricultural pests are one of the major challenges affecting crop health and agricultural productivity. Early identification of pests helps farmers and agricultural professionals take appropriate pest management measures.

To address this problem, **AgriPest AI** uses Deep Learning and Computer Vision to identify agricultural insect pests from uploaded images.

The project uses a custom CNN architecture built from scratch using TensorFlow and Keras and provides an interactive prediction interface using Streamlit.

## 🎯 Project Objectives

- Develop a CNN-based agricultural pest classification model.
- Identify insect pests from uploaded images.
- Apply image preprocessing and augmentation techniques.
- Train and evaluate a custom CNN architecture.
- Display predicted pest names, class numbers and confidence scores.
- Deploy the trained model through a Streamlit web application.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data handling |
| TensorFlow | Deep Learning framework |
| Keras | CNN model development |
| OpenCV | Image processing |
| Matplotlib | Visualization |
| Seaborn | Data visualization |
| Streamlit | Web application |

## 📂 Dataset

**Dataset:** IP102 – Insect Pest Classification Dataset

The IP102 dataset is a publicly available agricultural insect pest dataset containing images belonging to 102 insect pest categories.

For this project, 15 selected pest categories were used to develop the classification model.

Dataset source: https://github.com/xpwu95/IP102

## ⚙️ Project Workflow

1. **Dataset Collection:** Collected the IP102 insect pest image dataset.
2. **Data Understanding:** Explored image classes and dataset structure.
3. **Image Preprocessing:** Resized images and prepared them for model training.
4. **Image Augmentation:** Applied augmentation techniques to improve generalization.
5. **Model Building:** Developed a custom CNN architecture from scratch.
6. **Model Training:** Trained the CNN using TensorFlow and Keras.
7. **Model Evaluation:** Evaluated model performance using classification metrics.
8. **Deployment:** Developed an interactive Streamlit application.

## 🧠 CNN Architecture

The custom CNN architecture consists of:

- Input Layer
- Convolutional Layers
- ReLU Activation
- Max Pooling Layers
- Flatten Layer
- Fully Connected Dense Layers
- Softmax Output Layer

The CNN automatically learns visual features such as edges, textures, shapes and insect patterns to distinguish between pest categories.

## 🚀 Application Features

- Upload an insect image.
- Automatically preprocess the uploaded image.
- Predict the corresponding pest category.
- Display the predicted pest name.
- Display the pest class number.
- Display prediction confidence.
- Interactive interface built with Streamlit.

## 📁 Project Structure

```text
AgriPest-AI/
│
├── app.py
├── AgriPest_AI.ipynb
├── ip102_pest_model_102.keras
├── class_info_102.json
├── requirements.txt
├── background.webp
│
├── README.md
│
└── screenshots/
    ├── home.png
    └── prediction.png
```

*Adjust the filenames according to your final GitHub repository.*

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd AgriPest-AI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

Example `requirements.txt`:

```text
streamlit
tensorflow
numpy
pandas
opencv-python-headless
Pillow
matplotlib
seaborn
scikit-learn
```

Use compatible package versions for the environment in which your model was trained.

## 🔮 Future Enhancements

- Improve classification accuracy.
- Expand classification to additional IP102 pest categories.
- Explore transfer learning architectures.
- Implement real-time pest detection.
- Add pest-related information and management recommendations.
- Develop a mobile-friendly application.

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Deep Learning and Computer Vision.
- CNN architecture development.
- Image preprocessing and augmentation.
- Model training and evaluation.
- TensorFlow and Keras.
- Streamlit application development.
- Deploying an end-to-end AI solution.

## 👨‍💻 Author

**Santhosh Kumar Puppala**

B.Tech – Computer Science and Engineering (AI & ML)

Interested in Data Science | Machine Learning | Deep Learning | Artificial Intelligence

## 🙏 Acknowledgement

Special thanks to **Innomatics Research Labs**, my trainer **Nagaraju Ekkirala**, and mentor **Mohammad Afroz** for their guidance and support throughout my learning journey.

