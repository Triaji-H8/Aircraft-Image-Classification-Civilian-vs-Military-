# Aircraft Image Classification (Civilian vs Military)

## Project Overview
This repository contains a proof-of-concept deep learning project that classifies aircraft images into **civilian** or **military** categories.  
The motivation is to support accurate aircraft identification and minimize misinformation risks in OSINT forums, which could otherwise lead to misinterpretation of strategic military targets during conflicts.

## Dataset
- Total images: 1455
- Classes: `civilian_aircraft` and `military_aircraft`
- Sources:
  - [GitHub - milair-dataset](https://github.com/tlkh/milair-dataset/tree/master/images)  
  - [Planespotter & Bing Image Search](https://www.bing.com/images/search?q=commercial%20plane%20far%20away)  
  - Custom scraping with keywords:
    - "commercial plane far away"
    - "Plane in Sky Far Away"
    - "military aircraft"
    - "stealth bomber"

## Exploratory Data Analysis
- Civilian aircraft: wider color spectrum, more uniform shapes, often multiple aircraft in one photo.  
- Military aircraft: more monotonous colors, more diverse geometries.  
- Both categories have overlapping features, making classification challenging.  

## Model
- Architecture: Convolutional Neural Network (CNN)
- Training Accuracy: 94.43%
- Saved Model: `epoch_18.keras`

## Inference Example
Test image: [Airbus A330 (Wikipedia)](https://upload.wikimedia.org/wikipedia/commons/thumb/f/ff/F-WWCB_A330-203_Airbus_Industrie_TLS_27SEP13_%289972134676%29.jpg/250px-F-WWCB_A330-203_Airbus_Industrie_TLS_27SEP13_%289972134676%29.jpg)  

Prediction:
- Class: Civilian Aircraft  
- Confidence: ~100%  

## Repository Structure
```
├── notebook.ipynb                             # Training & analysis notebook
├── notebook_inference.ipynb                   # Inference notebook
├── epoch_18.keras                             # Trained model (not included here, stored separately)
└── README.md
```

## How to Use
1. Clone this repository  
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   ```
2. Open `P2G7_zhaky_baridwan_triaji_inference.ipynb`
3. Load the trained model `epoch_18.keras`
4. Run inference on your own aircraft images

## Future Work
- Expand dataset size and diversity  
- Apply transfer learning (e.g., ResNet, EfficientNet)  
- Deploy as a web app via Streamlit or Hugging Face Spaces  

---

Developed by Zhaky Baridwan Triaji 
