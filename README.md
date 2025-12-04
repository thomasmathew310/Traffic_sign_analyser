# 🚦 Traffic Sign Analyser

A Convolutional Neural Network (CNN) based traffic sign classification system built using the [GTSRB (German Traffic Sign Recognition Benchmark)](https://benchmark.ini.rub.de/gtsrb_news.html) dataset.

The project covers the **full ML workflow**:

- Data loading & preprocessing
- CNN model training and evaluation
- Metrics & confusion matrix analysis
- Single-image prediction via CLI
- Interactive demo with Streamlit
- REST API for inference with FastAPI



Notes on Real-World Behavior

The model performs very well on the GTSRB test set (real-world road photos)
It may behave differently on clean, vector-style icons from Google due to domain shift (different distribution).
This can be improved by:
Training with higher-resolution images (e.g., 48×48 or 64×64)
Adding icon-style images to the training data
Data augmentation and fine-tuning

---

## 📁 Project Structure

```text
Traffic Sign Analyser/
├── Data/
│   ├── Train.csv
│   ├── Test.csv
│   └── ... (image folders)
├── models/
│   └── traffic_sign_cnn.h5
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict_single.py
│   ├── app.py              # Streamlit UI
│   ├── api.py              # FastAPI service
│   ├── metrics_report.py   # metrics + confusion matrix
│   └── data_utils.py       # (optional shared preprocessing)
├── images/
│   ├── confusion_matrix.png
│   ├── streamlit_ui.png    # screenshot of app
│   └── api_docs.png        # screenshot of FastAPI docs
├── requirements.txt
├── Dockerfile
└── README.md
