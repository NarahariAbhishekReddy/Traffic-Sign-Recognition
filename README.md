# Traffic Sign Recognition

A deep learning system that classifies traffic signs from images — the kind of perception component used in self-driving cars and driver-assistance systems. Built with a convolutional neural network (CNN) trained on the German Traffic Sign Recognition Benchmark.

## Results

- **97% classification accuracy** on the test set
- **43 sign classes**, trained on ~50,000 images
- Flask web app: upload a sign image and get the prediction, with the sign's meaning **spoken aloud** (gTTS) and **translatable** into other languages

## How it works

1. Images are preprocessed with OpenCV (resizing, normalization) and fed to a CNN built with TensorFlow/Keras.
2. The trained model (`modelCNN.h5`) predicts one of the 43 classes.
3. `web.py` serves a Flask interface that displays the prediction, plays the sign's meaning as audio, and can translate it.

## Tech stack

Python · TensorFlow / Keras · OpenCV · NumPy · Pandas · scikit-learn · Flask · gTTS

## Repository contents

- `CNN.ipynb` — model development and training notebook
- `web.py` — Flask web application
- `modelCNN.h5` — trained model weights
- `Train/` / `Test/` — dataset splits, with `Test.csv` labels
- `traffic_sign_recognition.pptx` — project presentation

## Run it locally

```bash
# Create an environment with TensorFlow and Keras (Anaconda recommended)
pip install tensorflow keras opencv-python flask gTTS playsound
python web.py
```

Then open the local Flask page and upload a traffic sign image to see the classification, audio, and translation.

## Demo

Project walkthrough recording: https://umsystem.zoom.us/rec/share/Dm7D4DMLD71JuqbcVz82o04pHMdeRmZ1AfqtGDEKZmHR073G86qXnGzIRK0e-m6O.VkU8RiO_MPM_1UB5

---

*Built by Abhishek Narahari Reddy — Full Stack Engineer (Java / Spring Boot / React) at CME Group. [LinkedIn](https://www.linkedin.com/in/abhishekr998/)*
