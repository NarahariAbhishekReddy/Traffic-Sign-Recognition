# Traffic Sign Recognition

This was a grad school project where I built a system that looks at a photo of a traffic sign and tells you which sign it is. It's the same basic idea behind the perception stack in self-driving cars and driver-assistance features — the car "sees" a sign and reacts to it.

I trained a convolutional neural network on the German Traffic Sign Recognition Benchmark, which has around 50,000 images across 43 different sign types. The model ended up at about **97% accuracy** on the test set, which honestly surprised me a bit for a first serious CNN project.

## What it does

- Upload a traffic sign image and get the predicted sign back
- It also reads the meaning of the sign out loud (using gTTS), which was my favourite part to build — the idea was that a driver-assistance system could announce signs instead of just showing them
- The meaning can be translated into other languages

## How it's put together

`CNN.ipynb` is where the model was built and trained. The images get cleaned up with OpenCV first (resizing, normalising), then go through the CNN, which is built with TensorFlow/Keras. The trained weights are saved in `modelCNN.h5`.

`web.py` is a small Flask app that wraps the model so you can try it from a browser instead of a notebook. `Train/` and `Test/` hold the dataset splits, and the slides from our final presentation are in `traffic_sign_recognition.pptx` if you're curious.

## Running it

You'll want an environment with TensorFlow and Keras installed — I used Anaconda for this.

```bash
pip install tensorflow keras opencv-python flask gTTS playsound
python web.py
```

Then open the page Flask serves and upload a sign image.

## Demo

We recorded a walkthrough for the class presentation: https://umsystem.zoom.us/rec/share/Dm7D4DMLD71JuqbcVz82o04pHMdeRmZ1AfqtGDEKZmHR073G86qXnGzIRK0e-m6O.VkU8RiO_MPM_1UB5

## What's next

If I pick this up again, I'd like to run it over video instead of single images, so it can track signs as they pass by rather than classifying one photo at a time.

---

I'm Abhishek — a full stack engineer at CME Group in Chicago, mostly working in Java, Spring Boot and React these days. More about me on [LinkedIn](https://www.linkedin.com/in/abhishekr998/).
