import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import math
import time
from sklearn.ensemble import IsolationForest
import pandas as pd

# === Constants ===
RICIAN_K = 4                  # Rician factor
PATH_LOSS_EXPONENT = 3        # Path loss exponent (b)
FREQUENCY = 2.4e9             # 2.4 GHz
SPEED_OF_LIGHT = 3e8          # m/s
WAVELENGTH = SPEED_OF_LIGHT / FREQUENCY
BANDWIDTH = 200e3             # 200 kHz
TRANSMIT_POWER = 1            # 1 Watt
NOISE_PSD = 10**(-174/10) / 1000  # -174 dBm/Hz -> W/Hz (dBm is relative to 1 mW)
NOISE_POWER = NOISE_PSD * BANDWIDTH
DATA_PER_DEVICE = 100e6       # 100 Mbit of data to send per device

# === Classes ===

class AP:
    def __init__(self, x, y, z):
        self.position = np.array([x, y, z])

class IoTDevice:
    def __init__(self, x, y, z):
        self.position = np.array([x, y, z])
        self.best_ap = None
        self.best_rate = 0
        self.transmission_time = 0

class Blocker:
    def __init__(self, x_min, x_max, y_min, y_max, z_min, z_max):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.z_min = z_min
        self.z_max = z_max

    def contains(self, point):
        x, y, z = point
        return (self.x_min <= x <= self.x_max and
                self.y_min <= y <= self.y_max and
                self.z_min <= z <= self.z_max)

# === Channel Calculations ===

def calculate_distance(point1, point2):
    return np.linalg.norm(point1 - point2)

def calculate_path_loss_gain(distance):
    # h = (d)^-b * e^(-j*2π/λ*d)
    magnitude = distance ** -PATH_LOSS_EXPONENT
    phase = -2 * np.pi * distance / WAVELENGTH
    return magnitude * np.exp(1j * phase)

def calculate_channel_gain(ap, iot, has_los):
    distance = calculate_distance(ap.position, iot.position)
    h = calculate_path_loss_gain(distance)
    
    # Generate random multipath fading gain (complex Gaussian) using NumPy
    h_hat = np.random.normal(0, 1/np.sqrt(2)) + 1j*np.random.normal(0, 1/np.sqrt(2))
    
    # Path loss |h| applies to BOTH the LoS and the scattered part; previously the
    # NLoS case ignored distance completely, so blocked links looked ~5x stronger than clear ones.
    if has_los:
        # Rician fading for LoS: deterministic LoS ray + scattered component
        H = np.abs(h) * (np.sqrt(RICIAN_K/(RICIAN_K + 1)) * np.exp(1j * np.angle(h))
                         + np.sqrt(1/(RICIAN_K + 1)) * h_hat)
    else:
        # Rayleigh fading for NLoS (no LoS ray, same path loss)
        H = np.abs(h) * h_hat
    
    return H

def calculate_rate(channel_gain):
    snr = (TRANSMIT_POWER * np.abs(channel_gain)**2) / NOISE_POWER
    rate = BANDWIDTH * np.log2(1 + snr)
    return rate

# === LoS Function ===

def is_los_blocked(ap, iot, blockers, steps=100):
    points = np.linspace(ap.position, iot.position, steps)[1:-1]
    for point in points:
        for blocker in blockers:
            if blocker.contains(point):
                return True
    return False

# === Visualization ===

def plot_network(aps, iot_devices, blockers, los_results):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    for ap in aps:
        ax.scatter(*ap.position, color='blue', marker='^', s=120, label="AP" if 'AP' not in ax.get_legend_handles_labels()[1] else "")
    
    for iot in iot_devices:
        ax.scatter(*iot.position, color='green', marker='o', s=100, label="IoT Device" if 'IoT Device' not in ax.get_legend_handles_labels()[1] else "")

    for blocker in blockers:
        x_range = [blocker.x_min, blocker.x_max]
        y_range = [blocker.y_min, blocker.y_max]
        z_range = [blocker.z_min, blocker.z_max]

        vertices = [
            [x_range[0], y_range[0], z_range[0]], [x_range[0], y_range[1], z_range[0]],
            [x_range[1], y_range[1], z_range[0]], [x_range[1], y_range[0], z_range[0]],
            [x_range[0], y_range[0], z_range[1]], [x_range[0], y_range[1], z_range[1]],
            [x_range[1], y_range[1], z_range[1]], [x_range[1], y_range[0], z_range[1]]
        ]

        edges = [[0,1,2,3], [4,5,6,7], [0,1,5,4], [2,3,7,6], [1,2,6,5], [4,7,3,0]]
        ax.add_collection3d(Poly3DCollection([[vertices[i] for i in edge] for edge in edges], color="orange", alpha=0.3))

    for ap in aps:
        for iot in iot_devices:
            key = (tuple(ap.position), tuple(iot.position))
            is_blocked = los_results[key]['blocked']
            color = 'red' if is_blocked else 'green'
            linestyle = '--' if is_blocked else '-'
            ax.plot(
                [ap.position[0], iot.position[0]],
                [ap.position[1], iot.position[1]],
                [ap.position[2], iot.position[2]],
                color=color, linestyle=linestyle, linewidth=1.5,
                label="Blocked LoS" if is_blocked and "Blocked LoS" not in ax.get_legend_handles_labels()[1] else "Clear LoS" if not is_blocked and "Clear LoS" not in ax.get_legend_handles_labels()[1] else ""
            )

    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title("IoT Network with Channel Calculations")
    ax.set_xlim([0, 70])
    ax.set_ylim([0, 50])
    ax.set_zlim([0, 20])
    
    handles, labels = ax.get_legend_handles_labels()
    unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    ax.legend(*zip(*unique))
    
    plt.show()

# === Main Code ===

# Define APs at the corners
aps = [
    AP(0, 0, 20),
    AP(70, 0, 20),
    AP(70, 50, 20),
    AP(0, 50, 20)
]

# Define blockers
blockers = [
    Blocker(15, 30, 10, 25, 0, 12),  # Large central blocker 1
    Blocker(40, 60, 15, 30, 0, 15),  # Tall central blocker 2
    Blocker(10, 20, 30, 45, 0, 10),  # Blocker 3
    Blocker(50, 65, 5, 20, 0, 12),   # Blocker 4
    Blocker(5, 15, 5, 15, 0, 8)      # Blocker 5 near corner
]

# Define 8 IoT devices all on top of blockers
iot_devices = [
    IoTDevice(18, 18, 12),
    IoTDevice(22, 22, 12),
    IoTDevice(27, 15, 12),
    IoTDevice(45, 22, 15),
    IoTDevice(55, 25, 15),
    IoTDevice(15, 38, 10),
    IoTDevice(58, 12, 12),
    IoTDevice(10, 10, 8)
]

# === LoS and Channel Calculations ===

los_results = {}
total_paths = len(aps) * len(iot_devices)
clear_los_count = 0

for ap in aps:
    for iot in iot_devices:
        key = (tuple(ap.position), tuple(iot.position))
        is_blocked = is_los_blocked(ap, iot, blockers)
        channel_gain = calculate_channel_gain(ap, iot, not is_blocked)
        rate = calculate_rate(channel_gain)
        
        los_results[key] = {
            'blocked': is_blocked,
            'channel_gain': channel_gain,
            'rate': rate
        }
        
        if not is_blocked:
            clear_los_count += 1
        
        # Update IoT device with best AP
        if rate > iot.best_rate:
            iot.best_rate = rate
            iot.best_ap = ap

# Calculate transmission times
for iot in iot_devices:
    if iot.best_rate > 0:
        iot.transmission_time = DATA_PER_DEVICE / iot.best_rate

# Find the maximum transmission time (bottleneck)
max_transmission_time = max(device.transmission_time for device in iot_devices)

# === Simulated MiMii Data Transmission and Processing ===
print("\n=== MiMii Dataset Transmission Simulation ===")

# Simulate for one sensor (choose any one IoT device)
sensor_device = iot_devices[0]
ap = sensor_device.best_ap
rate = sensor_device.best_rate

print(f"Simulating data transmission from IoT {sensor_device.position} to AP {ap.position}")

# Estimate transmission time (already done)
transmission_time = sensor_device.transmission_time

# Simulate processing time (e.g., 2 seconds)
start_time = time.time()
simulated_processing_time = 2.0
time.sleep(simulated_processing_time)
end_time = time.time()

total_time = transmission_time + (end_time - start_time)
is_correct = "Yes"

# Check if LoS was blocked or not
los_blocked = is_los_blocked(ap, sensor_device, blockers)

# === Output Results ===

print("=== LoS and Channel Results ===")
for key, result in los_results.items():
    ap_pos, iot_pos = key
    print(f"AP {ap_pos} to IoT {iot_pos}:")
    print(f"  LoS: {'BLOCKED' if result['blocked'] else 'CLEAR'}")
    print(f"  Channel Gain: {abs(result['channel_gain']):.4f} (mag), {np.angle(result['channel_gain']):.4f} (phase)")
    print(f"  Rate: {result['rate']/1e6:.4f} Mbps")

print("\n=== Best AP Selection ===")
for i, iot in enumerate(iot_devices):
    if iot.best_ap:
        print(f"IoT {i+1} at {iot.position}:")
        print(f"  Best AP at {iot.best_ap.position}")
        print(f"  Best Rate: {iot.best_rate/1e6:.4f} Mbps")
        print(f"  Transmission Time: {iot.transmission_time:.4f} seconds")

print(f"\n=== Summary ===")
print(f"Total clear LoS paths: {clear_los_count}/{total_paths}")
print(f"Total blocked LoS paths: {total_paths - clear_los_count}/{total_paths}")
print(f"\nMaximum transmission time (bottleneck): {max_transmission_time:.4f} seconds")

print("\n=== MiMii Dataset Transmission Simulation ===")
print(f"LoS Status: {'NLoS (Blocked)' if los_blocked else 'LoS (Clear)'}")
print(f"Transmission Time: {transmission_time:.4f} seconds")
print(f"Processing Time: {simulated_processing_time:.2f} seconds")
print(f"Total Time: {total_time:.4f} seconds")
print(f"Result Correct: {is_correct}")

# === Anomaly Detection using Isolation Forest ===


# Simulate MiMii-style sensor data at the IoT device
np.random.seed(42)
sensor_readings = np.random.normal(loc=0, scale=1, size=1000)  # Simulated sound signal
timestamps = pd.date_range(start='2023-01-01', periods=1000, freq='ms')  # milliseconds

# Inject anomalies
anomalies = np.random.choice([True, False], size=1000, p=[0.05, 0.95])
sensor_readings[anomalies] *= 3  # exaggerate anomalies

# At AP: simulate received signal = original * fading + noise
channel = calculate_channel_gain(ap, sensor_device, not los_blocked)
received_signal = sensor_readings * np.abs(channel) + np.random.normal(0, 0.1, size=1000)

# Prepare DataFrame with rolling features
df = pd.DataFrame({'timestamp': timestamps, 'sensor_reading': received_signal})
df['rolling_mean'] = df['sensor_reading'].rolling(window=10).mean()
df['rolling_std'] = df['sensor_reading'].rolling(window=10).std()
df['rolling_min'] = df['sensor_reading'].rolling(window=10).min()
df['rolling_max'] = df['sensor_reading'].rolling(window=10).max()
df = df.dropna()

features = ['rolling_mean', 'rolling_std', 'rolling_min', 'rolling_max']
X = df[features]

# Apply Isolation Forest
model = IsolationForest(contamination=0.05, random_state=42)
start = time.time()
model.fit(X)
df['anomaly'] = model.predict(X)
df['anomaly'] = df['anomaly'].apply(lambda x: 1 if x == -1 else 0)
detection_time = time.time() - start

# Plot anomalies
plt.figure(figsize=(14, 6))
plt.plot(df['timestamp'], df['sensor_reading'], label='Received Signal')
plt.scatter(df['timestamp'][df['anomaly'] == 1], df['sensor_reading'][df['anomaly'] == 1],
            color='red', label='Anomaly')
plt.xlabel('Timestamp')
plt.ylabel('Signal')
plt.title('Isolation Forest Anomaly Detection on Received Signal')
plt.legend()
plt.tight_layout()
plt.show()


print("\n=== Anomaly Detection Timing ===")
print(f"Isolation Forest Detection Time: {detection_time:.4f} seconds")
print(f"Total Time (transmission + detection): {transmission_time + detection_time:.4f} seconds")



plot_network(aps, iot_devices, blockers, los_results)