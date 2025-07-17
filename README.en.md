

# Smart Voice Ordering System

This is a smart voice ordering system that integrates the Automatic Speech Recognition (ASR), Menu Query (QUE), and Delivery Order Management (DOM) modules. It enables a complete process from voice input to dish recognition and recommendation.

## Functional Modules

- **ASR (Automatic Speech Recognition)**: Includes training and prediction modules, used to convert user speech into text and perform intent recognition.
- **QUE (Menu Query)**: Provides menu reading, semantic matching, and query rewriting capabilities to help users find the appropriate dishes.
- **DOM (Delivery Order Management)**: Uses a deep learning model to classify user text input and determine whether it is a delivery order.

## Directory Structure

```
├── ASR
│   ├── predict.py                  # Speech recognition prediction script
│   ├── prediction_results.csv      # Prediction result file
│   └── train                       # ASR model training module
│       ├── decoder.py              # Decoder module
│       ├── encoder.py              # Encoder module
│       ├── forward_generate.py     # Forward propagation function
│       └── train.py                # Training script
├── DOM
│   └── takeout_classification.py   # Script for training and evaluating the delivery classification model
├── QUE
│   └── query.py                    # Menu query and semantic matching script
└── main.py                         # Main program entry
```

## Usage Instructions

1. **Prepare the Environment**  
   Ensure the following dependencies are installed (based on code inference):
   - PyTorch
   - Transformers
   - Datasets
   - Pandas
   - Torchvision (if speech processing is involved)

2. **Train the Models**
   - Run `ASR/train/train.py` to train the speech recognition model.
   - Run `DOM/takeout_classification.py` to train the delivery classification model.

3. **Speech Recognition and Prediction**
   - Use `ASR/predict.py` to perform speech recognition on audio files.
   - Use `main.py` to integrate all modules and run the complete voice ordering workflow.

4. **Menu Query**
   - Use `QUE/query.py` for menu semantic matching and query rewriting.

## Example Commands

```bash
# Run the main program
python main.py

# Train the speech recognition model
python ASR/train/train.py

# Train the delivery classification model
python DOM/takeout_classification.py

# Perform speech recognition prediction
python ASR/predict.py --audio_dir ./audio_samples
```

## Notes

- Audio files must conform to the model's input format (e.g., sample rate, audio channels).
- The menu file `menu.csv` should be placed in the appropriate path and must be in the correct format.
- Model weights are saved by default in specified directories; paths can be modified as needed.

## Open Source License

This project does not explicitly specify an open-source license. Please confirm the author's authorization method before use.