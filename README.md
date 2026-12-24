# Image OCR and seasonal forecasting

For image recognition, see the [standalone license plate API](https://github.com/aruzhan1919/license-plate-recognition-api) with a Dockerfile and evaluation script.

This original FastAPI demo handles two tasks through `POST /predict`. An image takes precedence over a numeric series.

## Data and approach

[PlateOCR](plate_ocr.py) crops the first YOLO detection and reads it with EasyOCR. If that produces no text, the fallback searches the full image for four letters and seven digits. It checks the format only. The [forecast](forecast.py) fits a trend and weekly sine and cosine terms to 30 simulated days. The API accepts at least seven observations and returns five estimates.

## Example output

The repository includes three vehicle images and one container image. They illustrate the workflow without establishing recognition accuracy. The chart shows an extrapolation from synthetic data.

![Synthetic daily history and five forecast points](forecast.png)

## Run locally

For the forecast alone, use a fresh Python environment and run the following from the root. The script regenerates `forecast.png`.

```bash
python -m pip install numpy matplotlib scikit-learn
python forecast.py
```

For OCR and the API, use Python 3.12 with compatible PyTorch wheels. Verify the source of `license_plate_detector.pt` before loading it. EasyOCR requests GPU acceleration and may download recognition weights at first use.

```bash
python -m pip install -r requirements.txt
python plate_ocr.py
python main.py
```

Open http://127.0.0.1:5000/docs and submit a sample image. The original endpoint loads the detector on the first image request and removes temporary uploads after processing. Forecasts run independently of the detector.
