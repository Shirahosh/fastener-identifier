# Fastener Identifier
Identifies a bolt, nut, washer or locating pin from a photo.

**Live app:** <https://fastener-identifier.streamlit.app/>

## How it works
MobileNetV2 with transfer learning (TensorFlow/Keras), served with Streamlit.
Predictions below 80% confidence are reported as "Not sure".

## Results
95.9% accuracy on 1,143 held-out images from the same public dataset.
Weakest class: locating pin (90.2% correctly identified).

## Dataset
Kaggle: manikantanrnair/images-of-mechanical-parts-boltnut-washerpin

## Limitations
- Recognises only four part types; other objects may be misclassified.
- Does not measure size.
- Not yet systematically tested on real-world phone photos.
