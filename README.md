# IoT Wireless Channel Simulation with Anomaly Detection

Simulates IoT devices sending data to Wi-Fi access points in a 3D room, then detects abnormal links with machine learning.

**Tech:** Python · NumPy · Matplotlib (3D) · pandas · scikit-learn

## What it models
- A 3D room with access points (APs), IoT devices and obstacles that can block line of sight
- **Rician fading** (K = 4) when there is line of sight, **Rayleigh** fading when it is blocked
- **Path loss** with exponent 3 at 2.4 GHz
- Shannon capacity with 200 kHz bandwidth, 1 W transmit power and thermal noise of -174 dBm/Hz
- Each device picks the AP with the best data rate, then the time to send 100 Mbit is computed
- **Isolation Forest** flags devices whose rate or transmission time is abnormal

## Run
```powershell
pip install -r requirements.txt
python step4_final.py
```
It prints per-device results and timing, and opens the 3D room plot and result charts.

## Background
Built in four steps for an IoT course: room geometry → channel model → AP selection → anomaly detection. `step4_final.py` is the final step. My separate ML abnormality-sensing assignment used this same program, so it is published here rather than as its own repository.

## Author
Mohammed Abu Ruwida ([@MohamedAbuRuwida](https://github.com/MohamedAbuRuwida))

## License
MIT, see [LICENSE](LICENSE).
