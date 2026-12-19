# Handwritten Digit Recognition using CNN

**Live demo:** https://handwritten-digit-recognition-tzzscysu75ec5eebq2mbhw.streamlit.app/

A web app that recognises a handwritten digit (0-9) drawn on a canvas.
It uses a Convolutional Neural Network (CNN) trained on the MNIST dataset
and a Streamlit interface.

## Features
- Draw a digit with the mouse and click **Predict**
- Shows the predicted digit, the confidence and the top 3 guesses
- Shows the 28 x 28 image the model actually received
- **Clear** button and safe handling of an empty canvas

## Tech stack
Python, TensorFlow/Keras, MNIST, Streamlit, streamlit-drawable-canvas, NumPy, Pillow

## Project files
- `train_model.py` - loads MNIST, trains the CNN, evaluates it and saves `mnist_cnn.keras`
- `app.py` - the Streamlit app (canvas, preprocessing, prediction)
- `requirements.txt` - Python packages needed
- `mnist_cnn.keras` - the trained model

## Run locally
```
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Limitations
- The model only knows the digits 0-9 and reads one digit at a time.
- Letters or shapes will still be forced into one of the 10 digits.
- Predictions can be wrong for handwriting that looks very different from MNIST.
