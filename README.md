# Handwritten digit OCR in Python

Classify a single handwritten digit from 0 through 9. A shallow feedforward network connects 64 grayscale inputs to one hidden layer of 64 ReLU units and 10 softmax outputs. Adam trains the network from scratch on each run using the digits dataset bundled with scikit-learn.

## Run

Use a Python virtual environment and run these commands from the repository root.

```sh
python3 -m pip install -r requirements.txt
python3 ocr.py
python3 ocr.py digit.png
python3 -m unittest -v
```

Supply your own PNG or JPEG with one upright digit, a plain light or dark background and a clear margin. The image loader estimates polarity from the border, crops the foreground, fits it inside a 6 × 8 box and centers it on an 8 × 8 canvas. Blank images raise an error. Multi-digit strings require separate segmentation.

## Evaluation

A stratified split with seed 42 reserves 360 of 1,797 samples for testing. The reference run classified 354 of 360 original feature vectors correctly (98.33%). Converting those samples to grayscale images and passing them through the image loader gave 325 of 360 (90.28%). Cropping and resampling change the input pixels. Accuracy on external handwriting and photos may differ.

## Big O complexity

For d inputs, h hidden units and c classes, a forward pass takes O(dh + hc) time. Model storage is O(dh + hc). Training for E epochs on n samples takes O(En(dh + hc)) time. Storing the dataset takes O(nd) space and a batch of size b uses O(b(d + h + c)) activation space. Image preprocessing uses O(p) time and space for p pixels.
