# 🩺 Medical Image Captioning with BLIP

## Overview
This repository implements an end-to-end pipeline for medical image captioning using a pre-trained BLIP model. The system is designed to generate descriptive captions for chest X-ray images and includes training, evaluation, inference, and API deployment.

## Key Features
- Fine-tune BLIP for medical image captioning
- Load paired image-caption data from CSV files
- Train and save a captioning model
- Run inference on single images
- Serve caption predictions via FastAPI
- Evaluate generated captions using BLEU score

## Repository Structure

```
medical-image-captioning-blip/
├── api/
│   ├── main.py            # FastAPI app entrypoint
│   └── routes.py          # API request handlers
├── data/
│   ├── raw/               # Chest X-ray image files
│   └── captions/          # Caption CSV datasets
├── outputs/
│   └── models/            # Saved model checkpoints
├── src/
│   ├── model/
│   │   └── blip_model.py  # BLIP model wrapper
│   ├── data_loader.py     # Dataset loader
│   ├── train.py           # Training script
│   ├── inference.py       # Inference script
│   ├── evaluate.py        # Evaluation script
│   └── service.py         # API caption service
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Requirements
- Python 3.8+
- PyTorch
- Transformers
- FastAPI
- Uvicorn
- Pillow
- NLTK
- python-multipart

Install dependencies:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> If you are using a GPU, install the CUDA-enabled PyTorch package.

## Data Format
The dataset CSV files must contain two columns: `image` and `caption`.

Example: `data/captions/train.csv`

```csv
image,caption
image1.png,No acute cardiopulmonary abnormality
image2.png,Right lower lobe opacity
```

Images should be stored in `data/raw/` and referenced by filename in the CSV.

## Usage

### 1. Train the Model

```powershell
python src/train.py
```

This script:
- loads `data/captions/train.csv`
- reads images from `data/raw/`
- fine-tunes the BLIP model
- saves the checkpoint to `outputs/models/blip_finetuned.pt`

### 2. Run Inference

```powershell
python src/inference.py
```

This script loads the first example from the training CSV and prints:
- generated caption
- ground truth caption

### 3. Run the API

```powershell
uvicorn api.main:app --reload
```

Open the interactive docs at:

`http://127.0.0.1:8000/docs`

### 4. Test the API

```powershell
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@data/raw/sample.png"
```

Response:

```json
{
  "caption": "generated caption text"
}
```

## Evaluation

Run the evaluation script:

```powershell
python src/evaluate.py
```

The current implementation computes average BLEU scores across predictions and references.

## Code Overview

- `src/model/blip_model.py`: wraps the Hugging Face BLIP processor and model.
- `src/data_loader.py`: loads images and captions from CSV for training.
- `src/train.py`: trains the model and saves the fine-tuned checkpoint.
- `src/inference.py`: runs a simple caption generation example.
- `src/evaluate.py`: evaluates generated captions using BLEU score.
- `src/service.py`: serves caption generation logic to the API.
- `api/routes.py`: defines the `/predict` endpoint for image uploads.
- `api/main.py`: bootstraps the FastAPI application.

## Notes

- The BLIP model weights are downloaded automatically from Hugging Face on first run.
- Replace or extend the dataset paths with your own medical imaging data for production use.
- You can add additional evaluation metrics such as ROUGE, CIDEr, or METEOR.

## License
This repository is provided for research and demonstration purposes.

## Acknowledgements
- BLIP by Salesforce
- Hugging Face Transformers
- FastAPI
