# Archive: explanatory text from the original notebooks
This file preserves every markdown cell of the two original notebooks (`legacy/radar.ipynb` and `legacy/radar_algo.ipynb`), unmodified and in notebook order, so the written explanations, comparison tables and design notes are not lost while the code is migrated into the tested package. The code cells are not reproduced here; see the notebooks themselves and `docs/MIGRATION_GUIDE.md`.
Treat the text as historical notes for the original notebooks. Statements about what the code does describe the *old* code (several of the old routines were wrong; see `docs/VALIDATION.md`). Hardware and chip comparison tables, application claims and any figures quoted here were not verified.

---

# radar.ipynb

<!-- radar.ipynb, markdown cell 0 -->
# Comprehensive Radar Systems and Signal Processing Guide

## Introduction

Radar (Radio Detection and Ranging) is a fundamental technology that uses electromagnetic waves to detect, track, and characterize objects. This comprehensive guide covers:
- Radar fundamentals and physics
- System architecture and components
- Signal processing techniques
- Applications across various domains
- Hardware implementations
- Signal processing algorithms
- Data-driven and machine learning approaches

---

# 1. Radar Applications

Radar technology has a wide range of applications across various fields. Here are some notable examples:

1. Aviation: Radar is used for air traffic control, weather monitoring, and collision avoidance systems in aircraft. It helps pilots navigate safely, especially in poor visibility conditions.
2. Maritime: Ships use radar for navigation, collision avoidance, and detecting other vessels and obstacles at sea. It is also used in port management and coastal surveillance.
3. Military: Radar is extensively used in defense for detecting and tracking enemy aircraft, missiles, and ships. It is also used in missile guidance systems and battlefield surveillance.
4. Weather Forecasting: Meteorologists use radar to monitor weather patterns, track storms, and predict severe weather events like hurricanes and tornadoes. Doppler radar is particularly useful for measuring wind speeds and detecting precipitation.
5. Automotive: Radar is used in advanced driver-assistance systems (ADAS) for features like adaptive cruise control, collision avoidance, and parking assistance. It helps improve vehicle safety and automation.
6. Geology and Archaeology: Ground-penetrating radar (GPR) is used to detect and map subsurface structures, such as buried artifacts, geological formations, and underground utilities.
7. Space Exploration: Radar is used in space missions to map the surface of planets, moons, and asteroids. It helps in studying the topography and composition of celestial bodies.

These are just a few examples of how radar technology is applied in various fields. Its ability to detect and track objects makes it an invaluable tool in many industries.

<!-- radar.ipynb, markdown cell 1 -->
---

## 1.1 Radar Fundamentals - Theory

### 1.1.1 Basic Principles

**Radar Range Equation** - The fundamental relationship for radar detection:

$$P_r = \frac{P_t G_t G_r \lambda^2 \sigma}{(4\pi)^3 R^4 L}$$

Where:
- $P_r$ = Received power
- $P_t$ = Transmitted power
- $G_t, G_r$ = Transmit and receive antenna gains
- $\lambda$ = Wavelength
- $\sigma$ = Radar cross-section (RCS) of target
- $R$ = Range to target
- $L$ = System losses

**Key Parameters**:

1. **Range**: Distance to target from transmitter
   - Formula: $R = \frac{ct}{2}$
   - where $c$ = speed of light, $t$ = round-trip delay

2. **Doppler Shift**: Frequency change due to target motion
   - Formula: $f_d = \frac{2v_r f_c}{c}$
   - where $v_r$ = radial velocity, $f_c$ = carrier frequency

3. **Resolution**:
   - Range resolution: $\Delta R = \frac{c}{2B}$ (where $B$ = bandwidth)
   - Doppler resolution: $\Delta f_d = \frac{1}{T}$ (where $T$ = integration time)

### 1.1.2 Signal Propagation and Wave Physics

1. **Electromagnetic Wave Propagation**:
   - Radar operates in free space following Maxwell's equations
   - Path loss: $L = 20\log_{10}\left(\frac{4\pi R}{\lambda}\right)$ dB
   - Multipath propagation affects received signals

2. **Radar Cross Section (RCS)**:
   - Measures how detectable a target is: $\sigma = 4\pi R^2 |S_{scattered}|^2 / |S_{incident}|^2$
   - Depends on target size, shape, material, and frequency
   - Stealth techniques minimize RCS

3. **Antenna Radiation Pattern**:
   - Beamwidth: Angular width of main lobe (typically -3dB points)
   - Sidelobe levels: Unwanted radiation in other directions
   - Gain: Directivity improvement over isotropic radiator

<!-- radar.ipynb, markdown cell 3 -->
## Radar in Agriculture

Radar technology has some fascinating applications in agriculture. Here are a few ways radar is being used to enhance farming practices:
1. Crop Monitoring: Radar sensors can monitor crop growth and health by measuring the height and density of plants. This helps farmers make informed decisions about irrigation, fertilization, and pest control.
2. Soil Moisture Measurement: Radar can be used to measure soil moisture levels, which is crucial for efficient irrigation management. By knowing the exact moisture content, farmers can optimize water usage and improve crop yields.
3. Weather Monitoring: Radar is used to monitor weather conditions, such as rainfall and storms, which can impact agricultural activities. Accurate weather data helps farmers plan their fieldwork and protect crops from adverse weather.
4. Ground Clearance Monitoring: Radar sensors are used in agricultural machinery to monitor ground clearance and ensure optimal operation. This helps in preventing damage to crops and machinery.
5. Collision Avoidance: Radar technology is used in autonomous agricultural machinery to detect obstacles and avoid collisions. This enhances the safety and efficiency of farming operations.
6. Sprayer Boom Height Control: Radar sensors help in maintaining the optimal height of sprayer booms, ensuring even distribution of fertilizers and pesticides. This leads to better crop protection and reduced chemical usage.

These applications demonstrate how radar technology can significantly improve the efficiency and productivity of agricultural practices.

<!-- radar.ipynb, markdown cell 4 -->
---

## 1.2 Radar Signal Processing Fundamentals - Theory

### 1.2.1 Pulse Compression

Pulse compression is one of the cornerstone techniques in modern radar systems. It allows radars to transmit long pulses (for high energy and detection range) while still achieving the fine range resolution normally associated with short pulses.

#### Motivation
- Long pulses → More transmitted energy → Better detection of weak targets.
- Short pulses → Better range resolution → Ability to distinguish closely spaced targets.
- Problem: You can’t have both simultaneously if you only vary pulse length.
- Solution: Pulse compression combines the energy advantage of long pulses with the resolution of short pulses.

#### Principle of Operation
Pulse compression works by modulating the transmitted pulse (in frequency or phase) and then applying a matched filter at the receiver to compress the energy in time.
- Transmit: A long pulse with modulation (e.g., chirp or phase coding).
- Receive: Apply a matched filter (correlator) that compresses the pulse into a narrow peak.
- Result: High energy + fine resolution.

#### Key Techniques
1. 	Linear Frequency Modulation (Chirp):
- Pulse frequency sweeps linearly across bandwidth $B$.
- After matched filtering, effective resolution is determined by $1/B$
.
- Widely used in radar and sonar.
2. 	Phase Coding:
- Pulse divided into sub-pulses with different phase shifts (e.g., Barker codes).
- Matched filter correlates with the code sequence.
- Provides good sidelobe suppression.

#### Mathematical Insight
- Range Resolution:
$\Delta R=\frac{c}{2B}$

- where $c$ is the speed of light, $B$ is the signal bandwidth.
- Compression Ratio (Processing Gain):
$G=\frac{T\cdot B}{1}$

- where $T$ is pulse duration.
- Large $T$ → more energy.
- Large $B$ → finer resolution.
- Their product defines how much compression is achieved.

#### Benefits
- High detection range (due to long pulse energy).
- Fine range resolution (due to large bandwidth).
- Better SNR after matched filtering.

#### Practical Considerations
- Sidelobes: Can mask weak targets near strong ones.
- Windowing & coding techniques are used to suppress sidelobes.
- Hardware limits: Bandwidth and phase stability constrain achievable compression.

**Matched Filter**:
- Maximizes SNR for a known signal
- Impulse response: $h(t) = s^*(T - t)$
- Output: $y(t) = \int_{-\infty}^{\infty} r(\tau) s^*(\tau - t) d\tau$

**Linear Frequency Modulation (LFM) Chirp**:
- Transmitted signal: $s(t) = A \cos(2\pi f_c t + \pi \frac{B}{T} t^2)$
- Bandwidth $B$ over duration $T$
- Pulse compression ratio: $\rho = B \times T$
- Compressed pulse width: $\tau_c = \frac{1}{B}$

<!-- radar.ipynb, markdown cell 6 -->
### 1.2.2 Doppler Processing

Doppler processing is the second major pillar of radar signal analysis (after pulse compression). While pulse compression improves range resolution, Doppler processing extracts velocity information from moving targets by exploiting the Doppler effect.

#### Motivation
- Range measurement comes from time delay of echoes.
- Velocity measurement comes from frequency shift due to target motion.
- Together, they allow radars to build a range–Doppler map that shows where targets are and how fast they move.

#### Principle of Operation
- A moving target causes a Doppler frequency shift in the returned signal:
$f_D=\frac{2v}{\lambda }$ 

- where $v$ is radial velocity, $\lambda$ is radar wavelength.
- By transmitting a pulse train (multiple pulses over time), the radar can measure phase changes between successive pulses.
- Applying a Fourier transform across pulses reveals Doppler frequencies → target velocities.

#### Processing Steps
1. 	Pulse Compression (per pulse): Achieve fine range resolution.
2. 	Collect multiple pulses (CPI – coherent processing interval): Build a sequence of echoes for each range bin.
3. 	Doppler FFT: Apply Fourier transform across pulses to extract Doppler frequencies.
4. 	Range–Doppler Map: 2D representation of target range vs. velocity.

#### Mathematical Insight
- Phase progression across pulses:
$\phi _n=2\pi f_DnT_r$ 

- where $T_r$ is pulse repetition interval (PRI).
- Velocity resolution:
$\Delta v=\frac{\lambda }{2NT_r}$

- where $N$ is number of pulses in CPI.
- Maximum unambiguous velocity:
$v_{max}=\frac{\lambda }{4T_r}$

#### Benefits
- Distinguishes moving targets from clutter (stationary returns).
- Provides velocity measurement in addition to range.
- Enables MTI (Moving Target Indication) and tracking radars.

#### Practical Considerations
- Ambiguity: High velocities may alias into wrong Doppler bins.
- Clutter suppression: Stationary clutter must be filtered out.
- Coherence: Requires stable oscillator and phase coherence across pulses.

**Coherent Integration**:
- Process $N$ pulses coherently to improve SNR
- Processing gain: $G = 10 \log_{10}(N)$ dB
- Doppler filter resolution: $\Delta f = \frac{1}{N \times T_{cpi}}$
- where $T_{cpi}$ = coherent processing interval

**Range-Doppler Processing**:
- 2D FFT: Range compression → Doppler processing
- Creates range-Doppler map for simultaneous range and velocity estimation

<!-- radar.ipynb, markdown cell 8 -->
### 1.2.3 Clutter Suppression

#### Why Clutter Suppression Matters
- Stationary clutter is often much stronger than target echoes.
- Without suppression, moving targets near clutter may be invisible.
- Essential for air surveillance, weather radar, maritime radar, and any system operating in cluttered environments.

#### Principle of Operation
Clutter suppression exploits the fact that:
- Stationary objects → Doppler frequency ≈ 0 Hz.
- Moving objects → Doppler frequency ≠ 0 Hz.
By filtering out the zero-Doppler band, radar can suppress clutter while retaining moving targets.

#### Techniques
1. 	MTI (Moving Target Indicator) Filters
- Subtract consecutive pulses (2-pulse canceller).
- Stationary echoes cancel out; moving targets remain.
- Equivalent to a high-pass filter in Doppler domain.
- Limitation: blind speeds (certain velocities also cancel).
2. 	Pulse-Doppler Processing
- Perform FFT across pulses.
- Explicitly filter out the low-frequency Doppler bins (near 0 Hz).
- Provides range–Doppler map with clutter suppressed.
3. 	Adaptive Filtering (STAP – Space-Time Adaptive Processing)
- Uses antenna array + Doppler filtering.
- Learns clutter characteristics and adaptively cancels them.
- Very effective in airborne radars.
4. 	Clutter Maps
- Build a statistical model of clutter in each range bin.
- Subtract or threshold against expected clutter power.

#### Mathematical Insight
- 2-pulse canceller transfer function:
$H(z)=1-z^{-1}$
- Cancels DC (stationary clutter).
- Acts as a notch filter at 0 Doppler frequency.
- Blind speeds:
$v_b=\frac{n\lambda }{2T_r},\quad n=1,2,3,...$
- Certain velocities produce Doppler shifts that also cancel out.
→ Solution: use staggered PRIs or higher-order cancellers.

#### Benefits
- Strong suppression of stationary clutter.
- Moving targets become visible even near strong clutter.
- Improves detection probability in real-world environments.

#### Practical Considerations
- Blind speeds must be managed.
- Non-stationary clutter (e.g., sea waves, foliage) produces low but nonzero Doppler → harder to suppress.
- Adaptive methods are needed in complex environments.

**Moving Target Indication (MTI)**:
- Filters clutter (stationary/slow-moving objects)
- Cancellation ratio: $\eta = 20 \log_{10}(I_c / I_t)$ dB
- Transfer function (simple 2-pulse canceler): $H(z) = 1 - z^{-1}$

**Adaptive Processing**:
- Uses reference cells to estimate clutter statistics
- LMS (Least Mean Squares) algorithm: $w(n+1) = w(n) + \mu e(n) x(n)$
- MVDR (Minimum Variance Distortionless Response)

<!-- radar.ipynb, markdown cell 11 -->
## Radar in Medical
Radar technology has some exciting applications in the medical field. Here are a few notable examples:
1. Vital Signs Monitoring: Radar sensors, especially mmWave sensors, can monitor vital signs like heart rate and breathing rate without physical contact. This non-intrusive method is particularly useful for continuous monitoring of patients, especially the elderly.
2. Fall Detection: Radar technology can accurately detect falls, which is crucial for elderly care. It can differentiate between normal activities and falls, providing timely alerts to caregivers.
3. Medical Imaging: Ultra-Wideband (UWB) radar is used in medical imaging to create detailed images of internal organs. It is particularly useful in cardiology, pneumology, and obstetrics for non-invasive imaging.
4. Patient Monitoring: Biomedical radar can monitor patient movements and activities, providing valuable data for healthcare providers. This technology is beneficial in hospitals and home care settings.
5. Sleep Monitoring: Radar sensors can monitor sleep patterns and detect sleep disorders. This application is valuable for diagnosing and treating conditions like sleep apnea.

These applications demonstrate how radar technology can enhance patient care and improve medical diagnostics.

<!-- radar.ipynb, markdown cell 12 -->
## Radar Freq Application
Radar systems operate across different frequency bands, each with unique properties that influence their performance, range, and resolution. Here's a brief overview of some common radar frequency bands and their applications:

1. HF (3-30 MHz): Used in coastal radar systems and over-the-horizon (OTH) radar for very long-range detection.
2. VHF (30-300 MHz): Applied retrospectively to early radar systems.
3. UHF (300-1000 MHz): Utilized in ground-penetrating radar and very long-range radar systems.
4. L Band (1-2 GHz): Employed in long-range air traffic control and surveillance.
5. S Band (2-4 GHz): Used in terminal air traffic control, long-range weather, and marine radar.
6. C Band (4-8 GHz): Commonly used in satellite transponders and weather radar.
7. X Band (8-12 GHz): Utilized in missile guidance, marine and weather radar, and ground surveillance.
8. Ku Band (12-18 GHz): Used for high-resolution mapping and satellite altimetry.
9. K Band (18-27 GHz): Employed by meteorologists to detect clouds and by police for speed detection.
10. Ka Band (27-40 GHz): Used for mapping, short-range radar, and airport surveillance.
11. mmWave (40-300 GHz): Applied in various radar applications, including automotive radar and high-resolution meteorological observation.

Understanding these frequency bands helps radar engineers design systems that maximize performance based on environmental conditions and application needs.

<!-- radar.ipynb, markdown cell 13 -->
## Ultra-Wideband (UWB) radar
Ultra-Wideband (UWB) radar is a fascinating technology that uses very low energy levels for short-range, high-bandwidth communications over a wide portion of the radio spectrum. Here are some key points about UWB radar:

1. High Precision: UWB radar can provide extremely precise location tracking, often down to just a few centimeters. This makes it ideal for applications requiring high accuracy.
2. Low Power Consumption: UWB technology operates with very low power, making it suitable for battery-operated devices and applications where energy efficiency is crucial.
3. Wide Bandwidth: UWB radar transmits information across a wide bandwidth (greater than 500 MHz), allowing for the transmission of a large amount of signal energy without interfering with conventional narrowband systems.
4. Applications: UWB radar is used in various fields, including medical imaging, automotive safety systems, indoor positioning, and communication systems. It is also used in smartphones for precise location tracking and secure communication3.
5. Non-Cooperative Radar Imaging: UWB radar has traditional applications in non-cooperative radar imaging, where it can detect and image objects without requiring cooperation from the target.

UWB radar's ability to provide high precision and low power consumption makes it a versatile and valuable technology in many industries.

<!-- radar.ipynb, markdown cell 14 -->
# Radar signal processing
Radar signal processing is a fascinating field that involves the analysis and interpretation of radar signals to detect, track, and identify objects. Here are some key concepts and techniques in radar signal processing:

1. Radar Basics: Radar stands for Radio Detection and Ranging. It works by transmitting electromagnetic waves and analyzing the echoes that return from objects. This helps determine the distance, speed, and characteristics of the objects.
2. Pulse Compression: This technique improves the resolution and range of radar systems by modulating the transmitted pulse and then compressing the received signal. It allows for better target detection and identification.
3. Doppler Processing: Doppler radar measures the change in frequency of the returned signal caused by the relative motion between the radar and the target. This helps in determining the target's velocity and distinguishing between moving and stationary objects.
4. Clutter Suppression: Clutter refers to unwanted echoes from objects like buildings, trees, or the ground. Techniques like Moving Target Indication (MTI) and adaptive filtering are used to suppress clutter and enhance target detection.
5. Synthetic Aperture Radar (SAR): SAR is a technique used to create high-resolution images of the ground or other surfaces. It involves moving the radar antenna along a path and combining the received signals to form a detailed image.
6. Adaptive Signal Processing: This involves using algorithms to adaptively filter and process radar signals in real-time. It helps in improving the detection and tracking of targets in complex environments.

<!-- radar.ipynb, markdown cell 15 -->
## Algorithm
- MUSIC (MUltiple SIgnal Classification)
   - Key Features: High-resolution, subspace-based method, accurate frequency estimation, and direction finding.
   - Advantages: Can resolve closely spaced signals, robust to noise, and provides high accuracy.
   - Disadvantages: Computationally intensive, requires knowledge of the number of sources, and sensitive to model errors.
- ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)
   - Key Features: Subspace-based method, similar to MUSIC, but uses rotational invariance properties.
   - Advantages: Computationally efficient, does not require spectral search, and provides high-resolution estimates.
   - Disadvantages: Requires knowledge of the number of sources, sensitive to model errors, and less robust to noise compared to MUSIC.
- Capon (Minimum Variance Distortionless Response)
   - Key Features: Beamforming-based method, minimizes output power while maintaining a distortionless response in the desired direction.
   - Advantages: High resolution, robust to noise, and does not require knowledge of the number of sources.
   - Disadvantages: Computationally intensive, sensitive to array calibration errors, and may suffer from signal cancellation.
- Bartlett (Conventional Beamforming)
   - Key Features: Simple beamforming method, uses a delay-and-sum approach.
   - Advantages: Easy to implement, computationally efficient, and robust to noise.
   - Disadvantages: Low resolution, cannot resolve closely spaced signals, and performance degrades with increasing noise.
- Root-MUSIC
   - Key Features: Variant of MUSIC, uses polynomial rooting to estimate signal parameters.
   - Advantages: Computationally efficient, provides high-resolution estimates, and robust to noise.
   - Disadvantages: Requires knowledge of the number of sources, sensitive to model errors, and less intuitive compared to MUSIC.

- Summary
   - MUSIC: High resolution, accurate, but computationally intensive.
   - ESPRIT: Efficient, high resolution, but sensitive to model errors.
   - Capon: Robust, high resolution, but computationally intensive.
   - Bartlett: Simple, efficient, but low resolution.
   - Root-MUSIC: Efficient, high resolution, but less intuitive.

<!-- radar.ipynb, markdown cell 16 -->
---

## 2.1 Direction of Arrival (DOA) Estimation - Theory

### 2.1.1 Beamforming Fundamentals
Beamforming is one of the most powerful techniques in radar and array signal processing. It allows us to steer and shape the radar beam electronically without physically moving the antenna, enabling radars to focus energy in specific directions and suppress interference from others.

#### Motivation
- Traditional radars use mechanically steered antennas → slow, bulky, limited agility.
- Beamforming with antenna arrays → fast, flexible, can track multiple targets simultaneously.
- Improves directional gain, interference rejection, and spatial resolution.

#### Principle of Operation
Beamforming exploits the fact that signals arriving at different antennas in an array have phase differences depending on the direction of arrival (DOA). By adjusting the weights (amplitude and phase) applied to each antenna element, we can constructively combine signals from a desired direction and destructively cancel signals from others.
- Transmit beamforming: Adjust antenna phases so transmitted waves add constructively in desired direction.
- Receive beamforming: Apply digital weights to received signals to maximize SNR for a chosen direction.

#### Mathematical Insight
For a uniform linear array (ULA) of  elements spaced by :
- Signal from direction $\theta$ arrives with phase shift:
$\phi =\frac{2\pi d\sin \theta }{\lambda }$ 

- Beamformer output:
$y(t)=\mathbf{w^{\mathnormal{H}}x}(t)$

- where $\mathbf{x}(t)$ is the vector of received signals, and  is the weight vector.
- Steering vector:
$\mathbf{a}(\theta )=\left[ \begin{matrix}1&e^{-j\phi }&e^{-j2\phi }&\dots &e^{-j(M-1)\phi }\end{matrix}\right] ^T$

Choosing $\mathbf{w}=\mathbf{a}(\theta )$ steers the beam to angle $\theta$.

#### Types of Beamforming
1. 	Conventional (Delay-and-Sum): Simple steering using phase shifts.
2. 	Adaptive Beamforming (MVDR, LMS): Dynamically adjusts weights to maximize SNR and suppress interference.
3. 	Digital Beamforming: Uses DSP/FPGA to form multiple beams simultaneously.
4. 	MIMO Radar Beamforming: Exploits multiple transmit/receive channels for diversity and resolution.

#### Benefits
- Electronic steering → no mechanical movement needed.
- Multiple beams → track several targets at once.
- Interference suppression → reject jammers/clutter.
- Higher gain → improved detection range.

#### Practical Considerations
- Requires phase coherence across array elements.
- Grating lobes appear if spacing $d>\lambda /2$.
- Hardware complexity increases with number of elements.

**Uniform Linear Array (ULA)**:
- Steering vector: $\mathbf{a}(\theta) = [1, e^{j\psi}, e^{j2\psi}, \ldots, e^{j(M-1)\psi}]^T$
- where $\psi = 2\pi d \sin(\theta) / \lambda$, $d$ = element spacing, $\theta$ = angle

**Beamformer Output**:
- $y(t) = \mathbf{w}^H \mathbf{x}(t)$
- where $\mathbf{w}$ = weight vector, $\mathbf{x}(t)$ = received signal vector

**Conventional (Bartlett) Beamformer**:
- Weights: $\mathbf{w} = \mathbf{a}(\theta_0) / M$
- Beampattern: $B(\theta) = \left| \mathbf{w}^H \mathbf{a}(\theta) \right|^2$

<!-- radar.ipynb, markdown cell 18 -->
### 2.1.2 Subspace-Based Methods

#### MUSIC (Multiple Signal Classification):
Multiple Signal Classification (MUSIC) is a high-resolution algorithm used in array signal processing to estimate the Direction of Arrival (DOA) of multiple signals impinging on an antenna array. It’s widely applied in radar, sonar, wireless communications, and acoustics.

##### Motivation
- Conventional beamforming (like Bartlett or Capon) has limited resolution.
- MUSIC exploits the structure of the signal and noise subspaces to achieve super-resolution, allowing it to distinguish signals arriving from closely spaced angles.

##### Principle of Operation
1. 	Array Model
- Assume $M$ sensors receive $K$ narrowband signals from directions $- \theta _1,\theta _2,\dots ,\theta _K$.
- Received signal vector:
$\mathbf{x}(t)=\mathbf{As}(t)+\mathbf{n}(t)$

- where $A$ is the steering matrix, $\mathbf{s}(t)$ are source signals, and $\mathbf{n}(t)$ is noise.
2. 	Covariance Matrix
- Estimate covariance:
$R_x=E[\mathbf{x}(t)\mathbf{x^{\mathnormal{H}}}(t)]$

3. 	Eigen-Decomposition
- Decompose $R_x$ into eigenvalues/eigenvectors.
- Signal subspace: spanned by eigenvectors corresponding to large eigenvalues.
- Noise subspace: spanned by eigenvectors corresponding to small eigenvalues.
4. 	MUSIC Spectrum
- For a candidate angle $\theta$, compute steering vector $\mathbf{a}(\theta )$.
- MUSIC pseudo-spectrum:
$P_{MUSIC}(\theta )=\frac{1}{\mathbf{a^{\mathnormal{H}}}(\theta )\, E_nE_n^H\, \mathbf{a}(\theta )}$

- $E_n$: matrix of eigenvectors spanning the noise subspace
- $E_nE_n^H$: projection operator onto the noise subspace
- Peaks in  indicate DOAs.

##### Benefits
- Super-resolution: Can resolve signals closer than the classical Rayleigh limit.
- Robust to noise: Exploits orthogonality between signal and noise subspaces.
- Widely used: Radar, sonar, wireless channel estimation, microphone arrays.

##### Practical Considerations
- Requires number of sources  to be known or estimated.
- Performance depends on SNR and number of snapshots.
- Computationally intensive (eigen-decomposition).

1. Compute received signal covariance: $\mathbf{R} = E[\mathbf{x}(t)\mathbf{x}^H(t)]$
2. Eigenvalue decomposition: $\mathbf{R} = \mathbf{U} \boldsymbol{\Lambda} \mathbf{U}^H$
3. Separate into signal and noise subspaces
4. MUSIC spectrum: $P_{MUSIC}(\theta) = \frac{1}{\mathbf{a}^H(\theta) \mathbf{U}_N \mathbf{U}_N^H \mathbf{a}(\theta)}$
5. Find peaks for DOA estimates

**Advantages**: High resolution, accurate frequency estimation
**Disadvantages**: Computationally intensive, requires knowledge of number of sources

<!-- radar.ipynb, markdown cell 20 -->
### 2.1.3 Minimum Variance Distortionless Response (MVDR/Capon)

The MVDR beamformer, also known as the Capon beamformer, is an adaptive array processing technique that improves resolution and interference suppression compared to conventional beamforming. It’s widely used in radar, sonar, wireless communications, and microphone arrays.

####  Motivation
- Conventional beamforming (delay-and-sum) has limited resolution and high sidelobes.
- MVDR minimizes the output power of the array while maintaining a distortionless response in the desired look direction.
- This allows strong suppression of interference and noise while preserving the target signal.

#### Principle of Operation
The MVDR beamformer solves the optimization problem:
$\min _{\mathbf{w}}\; \mathbf{w^{\mathnormal{H}}}R_x\mathbf{w}\quad \mathrm{subject\  to}\quad \mathbf{w^{\mathnormal{H}}a}(\theta _0)=1$
- $\mathbf{w}$ : beamforming weight vector
- $R_x$ : covariance matrix of received signals
- $\mathbf{a}(\theta _0)$ : steering vector for desired direction $\theta _0$
This means:
- Minimize output power (reduce interference/noise).
- Keep unity gain in the desired direction (no distortion).

#### Solution
The optimal MVDR weights are:
$\mathbf{w_{\mathnormal{MVDR}}}=\frac{R_x^{-1}\mathbf{a}(\theta _0)}{\mathbf{a^{\mathnormal{H}}}(\theta _0)R_x^{-1}\mathbf{a}(\theta _0)}$
This ensures distortionless response in the look direction while minimizing variance elsewhere.

#### MVDR Spectrum
For scanning across angles, the MVDR pseudo-spectrum is:
$P_{MVDR}(\theta )=\frac{1}{\mathbf{a^{\mathnormal{H}}}(\theta )R_x^{-1}\mathbf{a}(\theta )}$
- Peaks indicate signal directions.
- Compared to Bartlett, MVDR has sharper peaks and better interference rejection.

#### Benefits
- Higher resolution than conventional beamforming.
- Adaptive interference suppression.
- Distortionless response in desired direction.

#### Practical Considerations
- Requires accurate covariance matrix estimation.
- Sensitive to model mismatch (array calibration errors).
- Computationally more expensive (matrix inversion).

**Beamformer Design**:
- Minimize output power: $\min_{\mathbf{w}} \mathbf{w}^H \mathbf{R} \mathbf{w}$
- Subject to distortionless constraint: $\mathbf{w}^H \mathbf{a}(\theta_0) = 1$

**Optimal Weight Vector**:
$$\mathbf{w}_{MVDR} = \frac{\mathbf{R}^{-1} \mathbf{a}(\theta_0)}{\mathbf{a}^H(\theta_0) \mathbf{R}^{-1} \mathbf{a}(\theta_0)}$$

**MVDR Spectrum**:
$$P_{MVDR}(\theta) = \frac{1}{\mathbf{a}^H(\theta) \mathbf{R}^{-1} \mathbf{a}(\theta)}$$

---

<!-- radar.ipynb, markdown cell 23 -->
## Data-driven models
Data-driven models are increasingly being used in radar signal processing to enhance performance and accuracy. Here are some relevant data-driven models and techniques:

   - Deep Learning Models
      - Convolutional Neural Networks (CNNs): Used for tasks like human activity recognition (HAR) by processing radar-generated maps as visual data. CNNs can be combined with conventional radar signal processing methods to improve accuracy and efficiency.
   - Recurrent Neural Networks (RNNs): Suitable for time-series data analysis, RNNs can be used for target tracking and predicting the movement of objects in radar systems.
   - Generative Adversarial Networks (GANs): GANs can be used to generate synthetic radar data for training purposes, improving the robustness of radar systems.
   - Benchmark Datasets
      - RASPNet: A large-scale dataset for radar adaptive signal processing (RASP) applications, supporting the development of data-driven models within the radar community.
   - Hybrid Models
      - Hybrid CNN-RNN Models: Combining the strengths of CNNs and RNNs, these models can process both spatial and temporal information, making them suitable for complex radar signal processing tasks.

   - Applications
      - Human Activity Recognition (HAR): Using radar technology for applications in smart security systems, healthcare monitoring, and interactive computing.
      - Adaptive Signal Processing: Developing data-driven models for adaptive signal processing in radar systems, improving performance in various scenarios.

These data-driven models and techniques are transforming radar signal processing, enabling more accurate and efficient analysis of radar data.

<!-- radar.ipynb, markdown cell 24 -->
---

## 3.1 Deep Learning Models for Radar - Theory

### 3.1.1 Convolutional Neural Networks (CNN)

**Architecture for Radar Data**:
- Input: Range-Doppler map (2D feature)
- Conv layers: Extract spatial-temporal features
- Pooling layers: Reduce dimensionality, increase robustness
- FC layers: Classification/regression

**Example Architecture**:
```
Input (128×64) → Conv2D(32, 3×3) → ReLU → MaxPool(2×2) 
  → Conv2D(64, 3×3) → ReLU → MaxPool(2×2) 
  → Flatten → Dense(128) → ReLU → Dropout(0.5) 
  → Dense(num_classes) → Softmax
```

**Applications**:
- Target classification (aircraft, missile, drone, etc.)
- Activity recognition (running, falling, standing)
- Gesture recognition

<!-- radar.ipynb, markdown cell 26 -->
### 3.1.2 Recurrent Neural Networks (RNN/LSTM)

**Time-Series Processing**:
- Input: Sequence of range-Doppler maps
- LSTM units: Learn temporal dependencies
- Output: Sequence classification or prediction

**LSTM Cell Equations**:
- Forget gate: $f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$
- Input gate: $i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$
- Candidate: $\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$
- Cell state: $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$
- Output: $h_t = o_t \odot \tanh(C_t)$

<!-- radar.ipynb, markdown cell 28 -->
### 3.1.3 Generative Adversarial Networks (GAN)
GANs can fill data gaps, balance classes, and stress-test models by producing plausible range–Doppler maps. The discriminator pushes realism; the generator learns to mimic the distribution of real radar scenes.

Core idea and losses
- Generator: $G(z)\rightarrow \hat {x}$ where $z\sim \mathcal{N}(0,I)$ or $\mathcal{U}(-1,1)$.
- Discriminator: $D(x)\rightarrow [0,1]$ for real/fake probability.
- Non-saturating GAN losses:
- Generator: $\mathcal{L_{\mathnormal{G}}}=-\mathbb{E}[\log D(G(z))]$
- Discriminator: $\mathcal{L_{\mathnormal{D}}}=-\mathbb{E}[\log D(x)]-\mathbb{E}[\log (1-D(G(z)))]$
For radar, stability improves with DCGAN/WGAN-GP, spectral norm, and careful normalization of inputs.

Practical design for range–Doppler maps
- Input normalization: Scale maps to [−1, 1] for tanh output.
- Generator (DCGAN): Transposed convolutions with BatchNorm and ReLU; final tanh.
- Discriminator: Strided convolutions with LeakyReLU; optional spectral normalization; final sigmoid (or linear for WGAN).
- Conditioning (optional cGAN): Concatenate class embedding into generator/discriminator to synthesize class-specific maps (e.g., car, pedestrian, drone).

**Purpose**: Generate synthetic radar data for training

**Architecture**:
- Generator: $G(z) \rightarrow$ synthetic radar map
- Discriminator: $D(x) \rightarrow$ real or fake probability

**Loss Functions**:
- Generator loss: $\mathcal{L}_G = -\mathbb{E}[\log D(G(z))]$
- Discriminator loss: $\mathcal{L}_D = -\mathbb{E}[\log D(x)] - \mathbb{E}[\log(1-D(G(z)))]$

---

<!-- radar.ipynb, markdown cell 32 -->
## RL models
Reinforcement Learning (RL) models are increasingly being applied to radar systems to enhance their performance and automation. Here are some key aspects and examples of RL models in radar applications:

   - Key Aspects
      - Automatic Radar Detection: RL can be used to automatically adjust radar detection parameters, improving efficiency, precision, and automation. Traditional manual adjustment methods are often inadequate for modern radar systems, and RL offers a promising solution.
      - Radar-Evasive Path Planning: RL algorithms can be used to find optimal paths for aircraft to avoid or minimize radar detection and tracking. This involves creating a virtual environment and using RL algorithms like Deep Deterministic Policy Gradient (DDPG), Trust Region Policy Optimization (TRPO), and Proximal Policy Optimization (PPO) to generate optimal trajectories.
      - Radar Resource Management (RRM): RL methods can address RRM problems by enabling software agents to learn from interactions without relying on pre-developed models. This approach allows for more adaptive and efficient radar resource management.
   - Example Models
      - Deep Q-Network (DQN): Used for decision-making tasks in radar systems, such as optimizing radar parameters and resource allocation.
      - Policy Gradient Methods: Algorithms like PPO and TRPO are used for path planning and trajectory optimization in radar-evasive applications.
      - Meta-Reinforcement Learning: Combines offline RL and meta-RL methods to address the sample requirements of RL in radar control tasks, promoting practical applications of RL in radar operation.

These RL models and techniques are transforming radar systems, enabling more accurate, efficient, and automated radar operations.

<!-- radar.ipynb, markdown cell 33 -->
## Radar datasets
Here are some radar datasets that you might find useful:
   1. Awesome Radar Perception: A curated list of radar datasets, detection, tracking, and fusion. This repository includes datasets like nuScenes, DENSE, PixSet, Radar Scenes, Pointillism, and more. It also provides information on radar signature calibration, labeling, augmentation, and applications. 
   2. Open Radar Datasets: This GitHub repository is part of the Open Radar Initiative and includes datasets like the Outdoor Moving Object Dataset and the Assisted Living Dataset. These datasets contain doppler spectra and other useful information for radar research.
   3. Real Doppler RAD-DAR Database: Available on Kaggle, this dataset includes radar data captured with a state-of-the-art ubiquitous doppler radar. It provides valuable data for radar signal processing and analysis.

These datasets can be used for various radar applications, including autonomous driving, human activity recognition, and more.

<!-- radar.ipynb, markdown cell 34 -->
## MUSIC algorithm
The MUSIC (MUltiple SIgnal Classification) algorithm is a high-resolution technique used for frequency estimation and direction finding in radar systems. Here's a brief overview:

   - Key Features
      - Frequency Estimation: MUSIC can accurately estimate the frequencies of multiple signals, even in the presence of noise.
      - Direction Finding: It is widely used for estimating the direction of arrival (DOA) of signals, making it valuable in radar and communication systems.
      - Subspace Method: MUSIC is a subspace-based algorithm that decomposes the sensor covariance matrix into signal and noise subspaces.
   - How It Works
      - Signal Model: The received signal is modeled as a combination of multiple complex exponentials (signals) and Gaussian white noise.
      - Covariance Matrix: The algorithm computes the covariance matrix of the received signal.
      - Eigenvalue Decomposition: The covariance matrix is decomposed into eigenvalues and eigenvectors, separating the signal and noise subspaces.
      - Spectrum Estimation: The MUSIC spectrum is computed by projecting the steering vectors onto the noise subspace. Peaks in the spectrum correspond to the frequencies or directions of the signals.
   - Applications
      - Radar Systems: Used for target detection and tracking by estimating the direction of incoming signals.
      - Communication Systems: Helps in beamforming and interference mitigation by accurately estimating signal directions.
      - Sonar Systems: Applied in underwater acoustics for detecting and locating objects.

<!-- radar.ipynb, markdown cell 35 -->
# Radar chips
Radar chips, also known as radar sensors or radar modules, are essential components in various applications, including automotive, industrial, and consumer electronics. Here are a few notable examples:
1. Texas Instruments (TI): TI offers a broad portfolio of mmWave radar sensors, including 60-GHz and 77-GHz devices. These sensors are designed for automotive and industrial applications, providing high resolution, long range, and edge intelligence.
2. Infineon Technologies: Infineon's XENSIV™ radar sensors are used in automotive, IoT, and industrial applications. They offer a range of mmWave radar sensors, including 24GHz, 60GHz, and 77/79GHz, with capabilities such as direction, proximity, and speed detection.
3. Automotive Applications: Radar chips are widely used in automotive applications for features like adaptive cruise control, collision avoidance, and parking assistance. TI's automotive mmWave radar sensors, for example, provide high precision and versatility for dynamic driving scenarios.

These radar chips enable advanced sensing capabilities, making them crucial for various modern technologies.

<!-- radar.ipynb, markdown cell 36 -->
## Compare
Let's compare radar chips from Texas Instruments (TI), NXP, and Infineon based on some key features:

- Texas Instruments (TI)
   - Product Line: TI offers a range of mmWave radar sensors, including the IWR6843 and AWR1843.
   - Frequency: 60 GHz and 77 GHz.
   - Applications: Automotive, industrial, and consumer electronics.
   - Key Features: High resolution, long range, edge intelligence, and multiple receive antennas for better angle information.

- NXP
   - Product Line: NXP provides radar solutions like the MR3003 and MR2001.
   - Frequency: 24 GHz and 77 GHz.
   - Applications: Automotive, industrial, and smart home.
   - Key Features: High integration, low power consumption, and advanced signal processing capabilities.

- Infineon
   - Product Line: Infineon's XENSIV™ radar sensors, including the BGT24 and BGT60 series.
   - Frequency: 24 GHz, 60 GHz, and 77/79 GHz.
   - Applications: Automotive, industrial, IoT, and healthcare.
   - Key Features: Flexibility, on-chip monitoring functions, and support for various radar applications.

Each of these companies offers radar chips with unique features and capabilities, making them suitable for different applications.

<!-- radar.ipynb, markdown cell 37 -->
## Radar chips with output raw data
Radar chips that output raw data are essential for applications requiring custom signal processing. Here are a few examples:

- Texas Instruments (TI): TI offers mmWave radar sensors that can output raw ADC data. For instance, the AWR2544 radar sensor provides raw data output, which can be processed using external tools like MATLAB for custom applications. TI's Mmwave Radar Device ADC Raw Data Capture application report provides detailed information on capturing and interpreting raw data.

   - AWR2243 Radar Sensor
       - Frequency Range: 76-81 GHz
       - Channels: 4 transmit (TX) and 4 receive (RX) channels
       - ADC Sampling Rate: Up to 45 Msps
       - Operating Temperature Range: -40°C to 140°C
       - Applications: Advanced Driver Assistance Systems (ADAS), automotive radar, and industrial applications
       - Cascading Capability: The AWR2243 supports cascading multiple chips to create a larger radar system with more antennas, improving target detection and resolution.
       - Applications: Automotive radar systems, including Adaptive Cruise Control, Collision Warning, Emergency Braking, and Autonomous Driving.
       - Interfaces: Ethernet, I2C, SPI, UART, GPIOs, and 2-lane LVDS interface for raw ADC data and debug instrumentation.
   - The AWR2243 can be used in a cascaded configuration, where multiple chips are synchronized to work together. This allows for enhanced performance and higher resolution in radar systems. You can find more details about the AWR2243 and its cascading capabilities in the AWR2243 Cascade Application Report and the Imaging Radar Using Cascaded mmWave Sensor Reference Design.


- Infineon Technologies: Infineon's XENSIV™ radar sensors, such as the BGT24 and BGT60 series, also support raw data output. These sensors are used in various applications, including automotive and industrial, where custom signal processing is required.

   - The BGT60 series from Infineon Technologies includes advanced 60 GHz radar sensors designed for various applications. One notable example is the BGT60TR13C. Here are some key features and specifications:
       - Frequency: 60 GHz
       - Bandwidth: 5.5 GHz
       - Channels: 1 transmit (TX) and 3 receive (RX) antennas
       - Package: Antenna-in-package (6.5 x 5.0 x 0.9 mm³)
       - Power Consumption: Less than 5 mW (duty cycle)
       - Interfaces: SPI (Serial Peripheral Interface) for sensor configuration and data acquisition
       - Applications: Presence detection, touchless interaction, vital sensing, and more
       - The BGT60TR13C enables ultra-wide bandwidth FMCW operation and can detect human targets up to 15 meters away, with high sensitivity allowing for the detection of sub-millimeter movements2.

   - The BGT24 series from Infineon Technologies includes advanced 24 GHz radar sensors designed for various applications. Here are some key features and specifications of the BGT24LTR22 and BGT24MTR12:
       - BGT24LTR22
           - Frequency Range: 24.0 GHz to 24.25 GHz
           - Channels: 2 transmit (TX) and 2 receive (RX) channels
           - Key Features:
               - Fully integrated low phase noise VCO
               - Medium power amplifier with variable output power
               - Integrated power detectors
               - Homodyne low noise quadrature receivers
               - Configurable analog baseband amplification stages
               - Low power consumption
               - Multimode operation (Master/Slave)
               - Single supply voltage 1.5V
               - Small footprint (3.63mm x 3.63mm)
               - Applications: Smart home appliances, drone collision avoidance, traffic monitoring, security applications.
       - BGT24MTR12
           - Frequency Range: 24.0 GHz to 24.25 GHz
           - Channels: 1 transmit (TX) and 2 receive (RX) channels
           - Key Features:
               - Fully integrated low phase noise VCO
               - Switchable prescaler with 1.5GHz and 23kHz output
               - On-chip power and temperature sensors
               - Gilbert-based homodyne quadrature receiver
               - Low noise figure (NFSSB: 12 dB)
               - High conversion gain (26 dB)
               - Single supply voltage 3.3V
               - Low power consumption (660 mW)
               - Small footprint (VQFN-32-9 leadless plastic package)
           - Applications: Police speed meters, street lighting projects, intelligent door openers, tank level meters, motion detectors, intruder alarms.

- NXP: NXP's radar solutions, like the MR3003 and MR2001, provide raw data output for applications that need high integration and low power consumption.

   - The MR3003 is a high-performance 77 GHz radar transceiver developed by NXP Semiconductors. Here are some key features and specifications:
       - Frequency Range: 76-81 GHz
       - Channels: 3 transmit (TX) and 4 receive (RX) channels
       - Resolution: High angular resolution with TX phase rotation
       - Performance: Low phase noise and linearity for powerful separation of objects, long detection range due to high output power and low noise figure
       - Package: WLCSP (Wafer Level Chip Scale Package) 7.7 x 9.2 mm
       - Interfaces: MIPI-CSI2, LVDS, and analog data interfaces
       - Applications: Automotive radar systems, including front and corner radar applications for automated driving
       - The MR3003 is designed for automotive applications, providing high resolution and long-range capabilities2.

   - The MR2001 is a high-performance 77 GHz radar transceiver chipset developed by NXP Semiconductors. Here are some key features and specifications:
       - Frequency Range: 76-77 GHz
       - Channels: 2 transmit (TX) and 3 receive (RX) channels
       - Performance: High integration, low power consumption, and advanced signal processing capabilities
       - Applications: Automotive radar systems, including long-range radar (LRR), mid-range radar (MRR), and short-range radar (SRR) applications
       - Package: Scalable three-package solution consisting of a VCO (voltage-controlled oscillator), a two-channel transmitter (MR2001T), and a three-channel receiver (MR2001R)
       - Interfaces: SPI (Serial Peripheral Interface) for control and communication
       - Power Consumption: Low power consumption of 2.5 W for the total transceiver
       - The MR2001 chipset is designed to support fast modulation with simultaneous active channels, providing excellent spatial resolution and detection accuracy2.

These radar chips enable advanced sensing capabilities and allow developers to implement custom signal processing algorithms.

<!-- radar.ipynb, markdown cell 38 -->
# Lattice Avant vs Xilinx Ultrascale Zynq

- Lattice Avant
    - Frequency: Up to 25 Gbps SERDES
    - Logic Cells: Up to 637k
    - Memory: Up to 35.6 Mb embedded memory
    - Multipliers: Up to 7200 INT8 multipliers
    - External Memory Support: DDR4, LPDDR4, DDR5
    - Applications: AI/ML, computer vision, automotive sensor aggregation, industrial automation, aerospace
    - Key Features: High performance, low power consumption, advanced security features, small form factor2

- Xilinx Zynq UltraScale+
    - Frequency: Up to 1.5 GHz for Arm Cortex-A53, up to 600 MHz for Arm Cortex-R5F
    - Logic Cells: Up to 1.1 million
    - Memory: Up to 36 Mb UltraRAM, 35 Mb block RAM, 11 Mb distributed RAM
    - Multipliers: High DSP count for AI/ML and signal processing
    - External Memory Support: DDR4, LPDDR4, DDR3, LPDDR3
    - Applications: Advanced Driver Assistance Systems (ADAS), 5G wireless, industrial IoT, video processing, aerospace and defense
    - Key Features: Integrated ARM processors (Cortex-A53 and Cortex-R5F), GPU, high-speed interfaces, advanced security, and power management5

- Summary
    - Performance: Zynq UltraScale+ offers higher logic cell count and integrated ARM processors, making it suitable for high-performance applications requiring both processing power and FPGA flexibility.
    - Power Consumption: Lattice Avant is optimized for low power consumption, making it ideal for battery-operated and portable devices.
    - Applications: Both families are versatile, but Zynq UltraScale+ is more suited for applications requiring integrated processing power, while Lattice Avant excels in low-power, small form factor designs.

<!-- radar.ipynb, markdown cell 39 -->
## Lattice Avant
The Lattice Avant platform is designed to deliver high performance, low power consumption, and small form factor FPGAs for various applications. Here are some key features and details about the Lattice Avant family:

- Lattice Avant-E
    - Optimized for Edge Processing Applications: The Avant-E family is built using the 16nm FinFET Avant platform, offering high performance and low power consumption.
    - System Logic Cells: Up to 637k
    - Embedded Memory: Up to 35.6 Mb
    - Multipliers: Up to 7200 INT8 multipliers
    - External Memory Support: LPDDR4/DDR4 at 1866 Mbps
    - Applications: Automotive, communications, compute, and industrial market segments
    - Key Features: High logic capacity, small package options, efficient edge AI processing, and fast configuration.

- Lattice Avant-X
    - High-Speed Mid-Range FPGA: The Avant-X family delivers up to 637k System Logic Cells and up to 28 – 25G SerDes within the smallest package footprint in its class.
    - System Logic Cells: Up to 637k
    - Embedded Memory: Up to 35.6 Mb
    - Multipliers: Up to 7200 INT8 multipliers
    - External Memory Support: LPDDR4/DDR4 up to 2400 Mbps and DDR5 up to 2100 Mbps
    - Applications: Industrial networking, AI/ML, computer vision, and more
    - Key Features: Fast and flexible SerDes, low power consumption, efficient edge AI processing, and advanced security features.

- Lattice Avant Platform
    - Foundation: Built on the 16nm FinFET platform, offering industry-leading low power and small form factor mid-range FPGAs.
    - Performance: Features class-leading 25 Gb/s SERDES, hardened PCI Express, and external memory PHY interfaces.
    - Applications: Automotive sensor aggregation, industrial automation, aerospace, AI/ML, and computer vision.
    - The Lattice Avant family provides a range of options for different applications, offering high performance, low power consumption, and advanced features.

<!-- radar.ipynb, markdown cell 40 -->
---

# 4. Radar Signal Processing Pipeline - Best Practices

## 4.1 End-to-End Radar Processing

```
Transmitted Signal
       ↓
[Radar Front-End] → RF signals
       ↓
[A/D Conversion] → Digital samples
       ↓
[Range Compression] → Matched filtering
       ↓
[Doppler Processing] → Velocity estimation
       ↓
[CFAR Detection] → Target detection
       ↓
[Tracking & Fusion] → Multi-object tracking
```

## 4.2 Key Design Considerations

### Signal Processing
1. **Sampling Rate**: Nyquist criterion - $f_s \geq 2 B$ (at minimum)
2. **Integration Time**: Balance SNR gain vs. target dynamics
3. **Clutter Rejection**: Use adaptive techniques for varying environments
4. **Target Ambiguities**: Resolve range-Doppler ambiguities

### Hardware
1. **Antenna Design**: Optimize gain, beamwidth, sidelobe levels
2. **RF Components**: Minimize noise figure, linearity
3. **ADC Resolution**: 12-16 bits typical for radar
4. **Processing Power**: GPU/FPGA for real-time processing

### Algorithm Selection
1. **DOA Estimation**: MUSIC for high accuracy, Bartlett for simplicity
2. **Tracking**: Kalman filter for single target, JPDA for multi-target
3. **Classification**: CNN for images, SVM for features
4. **Parameter Estimation**: MLE for optimal performance

## 4.3 Common Challenges and Solutions

| Challenge | Solution |
|-----------|----------|
| Clutter suppression | MTI filtering, adaptive beamforming |
| Target masking | Multi-resolution processing, coherent integration |
| Multipath propagation | Waveform diversity, spatial filtering |
| Computational load | GPU acceleration, efficient algorithms |
| False alarms | CFAR detection, tracking confirmation |

## 4.4 Performance Metrics

1. **Detection Performance**: $P_d$ (Probability of Detection), $P_{fa}$ (False Alarm Rate)
2. **Estimation Accuracy**: $\Delta R$ (range error), $\Delta v$ (velocity error)
3. **Resolution**: Range resolution, Doppler resolution, Angular resolution
4. **Ambiguities**: Range ambiguity, velocity ambiguity
5. **Processing Efficiency**: Latency, computational complexity

---

<!-- radar.ipynb, markdown cell 42 -->
## Contactless radar breathing measurement
You can measure breathing by tracking chest wall micro-motions with CW/FMCW radar and converting phase or range oscillations into respiratory rate and tidal pattern. Modern implementations use mmWave (60–120 GHz) for high displacement sensitivity and compact antennas.

### Signal model and sensing choices
- CW phase sensing (single- or dual-antenna):
- Displacement $x(t)$ modulates received phase: $\phi (t)\approx \frac{4\pi }{\lambda }x(t)+\phi _0$.
- Breathing displacements of a few millimeters at $\lambda$ = 5 mm (60 GHz) yield multi-radian phase swings, enabling robust extraction with phase unwrapping.
- FMCW range tracking:
- Beat frequency gives range bins; select the bin of the chest wall and track its phase or instantaneous range over time:
$r(t)=r_0+x(t),\quad x(t)\mathrm{\  is\  quasi-periodic\  at\  }0.1\mathrm{–}0.5\  \mathrm{Hz\  (6–30\  bpm)}$
- Advantage: spatial separation from clutter and multi-target scenes; can suppress interference by gating or adaptive filtering.
- mmWave benefits:
- Small antennas, finer range resolution, stronger phase sensitivity; used in hospital-grade prototypes and research devices for noncontact vital signs.

### Processing pipeline
- 1) Acquisition and front-end
- Choose CW or FMCW radar; set safe output power and PRF/frame rate.
- Place radar 0.3–2 m from the subject, line-of-sight to thorax.
- 2) Range–Doppler pre-filtering (FMCW)
- Compute range FFT per chirp and Doppler FFT across chirps.
- Pick the dominant stationary range bin around the chest wall (lowest Doppler around breathing band) and maintain a track with a simple gate or Kalman filter.
- 3) Phase/displacement extraction
- From the selected bin’s complex I/Q, unwrap phase:

- Optional: use arctangent demodulation and remove DC drift.
- 4) Motion interference suppression
- Combine two spatial channels or dual radars and subtract common-mode motion; or apply PCA/ICA to separate breathing from bulk motion.
- High-pass (0.05 Hz) to remove posture drift; band-pass  to isolate breathing.
- 5) Rate and pattern estimation
- Estimate respiratory rate with autocorrelation or FFT peak:

- Use short-time windows (20–60 s) with overlap; track tidal pattern and amplitude changes.
- 6) Quality and confidence
- Compute SNR in the breathing band, coherence across channels, and a validity flag for downstream use.
These steps match published contactless mmWave vital-sign workflows and demonstrate robust performance in home and hospital settings.

### Practical design parameters
- Waveform: Short FMCW chirps (e.g., , , 64–256 chirps per frame) or CW with IQ sampling.
- Range resolution: $\Delta r=\frac{c}{2B}$. At $B=500\  \mathrm{MHz}, \Delta r\approx 0.3\  \mathrm{m}$; sub-bin phase tracking refines displacement.
- Breathing band: 0.1–0.5 Hz (6–30 bpm). Use band-pass filter and notch removal if mains interference present.
- Dual-radar/channel layouts: Place sensors with slight baselines to decorrelate environmental motion; fuse signals to suppress interference.
- Deployment: Mount on bedside table or wall; reduce specular clutter with slight tilt; maintain privacy and comfort in clinical settings.

### Robustness and edge cases
- Multi-person scenes: Track multiple bins; apply data association and per-bin band-pass + rate extraction; reject bins with low coherence.
- Large body motions: Freeze tracking when motion energy outside breathing band spikes; resume with re-acquisition. Dual-channel subtraction helps.
- Occlusion/clutter: Use adaptive range bin selection by maximizing breathing-band power over near-field bins; avoid specular saturations.
- Privacy and comfort: Radar is noncontact and works through clothing and blankets; ensure regulatory compliance and safe power levels.

---

# radar_algo.ipynb

<!-- radar_algo.ipynb, markdown cell 0 -->
# Radar Algorithm Modeling and Simulation - Comprehensive Guide

## Overview & Organization

This notebook provides a comprehensive treatment of radar signal processing algorithms, from fundamental principles to advanced adaptive techniques. Content is organized into three logical sections:

### **Part 1: Fundamentals** 
- I/Q Signal Representation
- Array Signal Processing Basics  
- Signal Impairments (IQ Imbalance, DC Offset)

### **Part 2: Target Detection & Localization**
- Range-Doppler Processing
- CFAR (Constant False Alarm Rate) Detection
- Time Difference of Arrival (TDoA)
- Range Migration and Correction

### **Part 3: Advanced Adaptive Processing**
- Space-Time Adaptive Processing (STAP)
- Adaptive Beamforming
- Clutter Cancellation
- Interference Suppression

Each section contains both theory and practical implementation examples.

---

## Table of Contents

**Part 1: Signal Fundamentals**
1. I/Q Representation & Complex Baseband Processing
2. Array Signal Model & Array Manifold
3. IQ Channel Imbalance - Sources & Compensation

**Part 2: Detection & Localization**
4. Range-Doppler Maps for Target Detection
5. CFAR Detection Algorithms
6. Time Difference of Arrival (TDoA) Localization
7. Range Migration Techniques

**Part 3: Advanced Processing**
8. Clutter Cancellation Fundamentals
9. Space-Time Adaptive Processing (STAP)
10. Adaptive Beamforming Concepts
11. Practical RF Adaptive Signal Processing

---

<!-- radar_algo.ipynb, markdown cell 1 -->
# PART 1: SIGNAL FUNDAMENTALS

## 1. I/Q REPRESENTATION & COMPLEX BASEBAND PROCESSING

### Fundamental Concept: Why I/Q?

Modern radar and communication systems must efficiently represent and process RF (radio frequency) signals. Direct processing at RF frequencies (GHz) is computationally expensive. Instead, we use **complex baseband representation**, which shifts signals to DC (zero frequency) while maintaining all information.

**The Problem:** An RF signal oscillates rapidly:
$$s_{\text{RF}}(t) = A(t) \cos(2\pi f_c t + \phi(t))$$

where $f_c$ is the carrier frequency (GHz range). Processing this directly requires:
- Sampling at >2·$f_c$ (massive data rates)
- High-frequency arithmetic (expensive hardware)

**The Solution:** Extract the **complex envelope** or **baseband signal**:
$$s_{\text{baseband}}(t) = I(t) + j \cdot Q(t)$$

This complex signal contains all the information of the RF signal but at much lower frequencies.

### Mathematical Relationship: From RF to Baseband

Any narrowband RF signal can be written as:
$$s_{\text{RF}}(t) = \text{Re}\{s_{\text{baseband}}(t) \cdot e^{j 2\pi f_c t}\}$$

$$s_{\text{RF}}(t) = \text{Re}\{[I(t) + jQ(t)] \cdot e^{j 2\pi f_c t}\}$$

Expanding using $e^{j\theta} = \cos\theta + j\sin\theta$:

$$s_{\text{RF}}(t) = I(t)\cos(2\pi f_c t) - Q(t)\sin(2\pi f_c t)$$

**Key insight:** The RF signal is a superposition of:
- **In-Phase (I):** Modulates the cosine carrier
- **Quadrature (Q):** Modulates the sine carrier (90° phase shift)

### Why Quadrature? (The 90° Angle Matters)

Cosine and sine are **orthogonal** functions:
$$\int_0^T \cos(2\pi f_c t) \cdot \sin(2\pi f_c t) dt = 0$$

This orthogonality means:
- I and Q channels are **independent** (no crosstalk)
- You can transmit **two signals** simultaneously on the same carrier frequency
- Receiver can **separate them** perfectly with ideal filters

**Example:** 16-QAM modulation uses 4 bits per symbol by mapping to 16 unique (I,Q) combinations.

### Receiver-Side: How to Generate I/Q

At the receiver, the RF signal $s_{\text{RF}}(t)$ is mixed with local oscillators (LOs) at the carrier frequency:

$$I(t) = s_{\text{RF}}(t) \cdot \cos(2\pi f_c t) \rightarrow \text{LPF} \rightarrow I_{\text{out}}(t)$$
$$Q(t) = s_{\text{RF}}(t) \cdot \sin(2\pi f_c t) \rightarrow \text{LPF} \rightarrow Q_{\text{out}}(t)$$

The **Low Pass Filter (LPF)** removes the high-frequency components, leaving only the baseband.

### Complex Signal Representation

Combining I and Q as a complex number:
$$s(t) = I(t) + j \cdot Q(t)$$

**Equivalent representations:**
- **Rectangular form:** $s(t) = I(t) + jQ(t)$
- **Polar form:** $s(t) = A(t) e^{j\phi(t)}$ where:
  - $A(t) = \sqrt{I^2(t) + Q^2(t)}$ is the envelope (magnitude)
  - $\phi(t) = \arctan(Q(t)/I(t))$ is the phase

### Array Signal Model with I/Q

In radar systems with antenna arrays receiving a narrowband signal from angle $\theta$:

$$\mathbf{x}(t) = \mathbf{a}(\theta) s(t) + \mathbf{n}(t)$$

where:
- $\mathbf{a}(\theta) = [1, e^{jk \cdot d \sin\theta}, e^{j2k \cdot d \sin\theta}, ...]^T$ is the **array manifold** (steering vector)
- $s(t) = I(t) + jQ(t)$ is the complex baseband signal
- $\mathbf{n}(t)$ is noise vector
- $k = 2\pi/\lambda$ is the wavenumber
- $d$ is the element spacing

Each antenna element receives the same signal but with a **phase shift** that depends on the angle of arrival.

---

## In-Phase and Quadrature Array Signal Processing
In-Phase and Quadrature (I/Q) Array Signal Processing is a foundational technique in modern radar, wireless communication, and sensor systems. It combines spatial filtering (via antenna arrays) with complex baseband processing to extract directional, spectral, and temporal information from received signals.

### Core Concepts
#### I/Q Representation
Signals are decomposed into:
- In-Phase (I): Real part, modulates cosine carrier.
- Quadrature (Q): Imaginary part, modulates sine carrier.
Together, they form a complex baseband signal:
x(t) = I(t) + jQ(t)

This enables:
- Efficient modulation/demodulation
- Complex filtering and beamforming
- Doppler and phase analysis

#### Array Signal Model
For an array of M elements receiving a narrowband signal from angle \theta, the received signal is:
\mathbf{x}(t) = \mathbf{a}(\theta) s(t) + \mathbf{n}(t)
Where:
- \mathbf{a}(\theta): Array manifold vector (steering vector)
- s(t): Complex baseband signal (I/Q)
- \mathbf{n}(t): Noise vector
Each element receives a phase-shifted version of the signal, captured in the I/Q domain.

### Key Processing Techniques
- Beamforming
  - Combines I/Q signals across elements to enhance signals from desired directions.
  - Weight vector \mathbf{w} applied to form output:
y(t) = \mathbf{w}^H \mathbf{x}(t)
- Direction of Arrival (DoA) Estimation
  - Uses I/Q data to estimate incoming signal angles.
  - Algorithms: MUSIC, ESPRIT, Capon.
- Space-Time Adaptive Processing (STAP)
  - Jointly processes spatial (array) and temporal (pulse) I/Q data.
  - Suppresses clutter and interference.
- Polarization Diversity
  - I/Q channels can encode orthogonal polarizations.
  - Enhances target discrimination and channel capacity.
- Digital Downconversion
  - Converts RF signals to baseband I/Q using mixers and filters.
  - Enables flexible DSP-based analysis.

### Applications
- MIMO and Massive MIMO: Spatial multiplexing and channel estimation.
- Radar and sonar: Target detection, tracking, and imaging.
- SDR platforms: Flexible I/Q processing on FPGA or DSP.
- Acoustic arrays: Sound source localization and beam steering.

<!-- radar_algo.ipynb, markdown cell 2 -->
## 2. IQ CHANNEL IMBALANCE - THEORY & COMPENSATION

### What Is IQ Imbalance and Why It Matters

**Definition:** IQ imbalance refers to deviations from the ideal I/Q signal processing chain. These imperfections cause:
- I and Q channels to have **unequal amplitudes** (gain mismatch)
- I and Q carriers to have **nonideal 90° phase shift** (phase mismatch)
- **DC offsets** in both channels (bias)
- Resulting in signal **distortion and performance degradation**

### Mathematical Model of IQ Imbalance

**Ideal case:** Received RF signal perfectly converted to baseband:
$$s_{\text{ideal}}(t) = I(t) + j \cdot Q(t)$$

**Real case with impairments:**
$$s_{\text{impaired}}(t) = [G_I \cdot I(t) + O_I] + j \cdot [G_Q \cdot Q(t) + O_Q \cdot e^{j\Delta\phi}]$$

where:
- $G_I, G_Q$: Amplitude gains (ideally both = 1)
- $O_I, O_Q$: DC offsets
- $\Delta\phi$: Phase deviation from ideal 90°
- Typical impairment levels: 1-5% amplitude mismatch, 1-10° phase error

### Physical Sources of IQ Imbalance

**1. Gain Mismatch ($G_I \neq G_Q$)**
- Unequal amplifier gains in I and Q paths
- Mismatched mixer levels
- Different filter responses

**2. Phase Error ($\Delta\phi \neq 0°$)**
- LO (Local Oscillator) quadrature generation errors
- Mismatched component delays
- Imperfect 90° hybrid couplers

**3. DC Offset**
- Asymmetric biasing in mixers/amplifiers
- Temperature drift in op-amps
- Manufacturing tolerances

**4. Timing Mismatch**
- Sampler skew between I and Q ADCs
- Trigger phase differences

### Effects on Signal Quality

**1. Constellation Distortion**
For QPSK (Quadrature Phase Shift Keying):
- Ideal: 4 points at ±45° angles
- With imbalance: Points become **elliptical** rather than circular
- Symbol cloud spreads, reducing margin to noise

**2. Carrier Leakage (DC Offset)**
The DC components create a **strong signal at DC**:
- In frequency domain, appears as spike at $f=0$
- Can saturate AGC (Automatic Gain Control)
- Effectively reduces dynamic range

**3. Image Interference**
In direct-conversion receivers with phase/gain imbalance, an **image signal** appears at frequency $-f_{\text{signal}}$, causing **self-interference**.

**4. Reduced SNR (Signal-to-Noise Ratio)**
- Effective distortion acts as additional noise
- SNR degradation: 1-5 dB typical for 3-5% imbalance

### Detection and Compensation Strategy

**Three-step approach:**

**Step 1: Estimation**
- Use **known pilot symbols** or **preambles**
- Compute I and Q statistics (mean, variance)
- Estimate: $\hat{G}_I, \hat{G}_Q, \hat{O}_I, \hat{O}_Q, \hat{\Delta\phi}$

**Step 2: Correction (Offline)**
- Compute correction matrix:
$$\mathbf{C} = \begin{bmatrix} G_I^{-1} & 0 \\ 0 & G_Q^{-1} e^{-j\Delta\phi} \end{bmatrix}$$
- Apply to received signal: $s_{\text{corrected}} = \mathbf{C} \cdot s_{\text{impaired}}$

**Step 3: Continuous Tracking (Adaptive)**
- Use **LMS or RLS** algorithms to continuously adapt
- Track slow drifts due to temperature, aging
- Update correction coefficients every frame or symbol

### Practical Compensation Techniques

**1. DC Blocking (Capacitive Coupling)**
$$s_{\text{corrected}} = s_{\text{received}} - \text{mean}(s_{\text{received}})$$
Removes DC offset but no amplitude/phase correction.

**2. Magnitude-Assisted Decision Feedback Equalizer (MA-DFE)**
Uses signal **magnitude** to construct error:
$$e = \text{magnitude}(s) - \text{magnitude}(s_{\text{ideal}})$$
Robust to phase noise, effective for PAM4.

**3. Phase-Assisted DFE (PA-DFE)**
Includes **phase** in error function:
$$e = s - s_{\text{ideal}} \cdot e^{j\phi_{\text{err}}}$$
Better performance but requires accurate phase reference.

**4. Blind Equalization (Constellation-based)**
Uses **eye diagram** or **constellation feedback** without explicit training:
- Minimize spread of symbol clusters
- Iteratively adjust I/Q gains and phases

---

## IQ channel imbalance
IQ channel imbalance refers to mismatches in amplitude, phase, or DC offset between the in-phase (I) and quadrature (Q) components of a signal, which can distort modulation and degrade system performance.

## In-phase (I) and Quadrature (Q) components
The in-phase (I) and quadrature (Q) components are the backbone of modern communication systems, especially in quadrature modulation schemes like QPSK, QAM, and OFDM. Here's a breakdown of what they are and why they matter:

A modulated signal can be represented as:
s(t) = I(t) \cdot \cos(2\pi f_c t) - Q(t) \cdot \sin(2\pi f_c t)

- I(t): The in-phase component, modulates the cosine carrier.
- Q(t): The quadrature component, modulates the sine carrier.
- f_c: Carrier frequency.
Together, they form a complex baseband signal:
s(t) = I(t) + jQ(t)
This representation allows for efficient modulation, demodulation, filtering, and DSP.

Why Use I/Q Representation?
- Quadrature modulation enables transmitting two signals simultaneously on the same carrier.
- It simplifies digital signal processing by converting RF signals to baseband.
- Enables complex modulation schemes like 16-QAM, 64-QAM, etc.
- Facilitates channel estimation, equalization, and error correction.

How Are I/Q Signals Generated?
- Transmit side: A baseband signal is split into I and Q paths, each modulated by cosine and sine carriers, then summed.
- Receive side: The RF signal is mixed with cosine and sine to recover I and Q, then digitized and processed.

Common Issues
- IQ imbalance: Amplitude or phase mismatch between I and Q.
- DC offset: Causes carrier leakage.
- Timing mismatch: Leads to inter-symbol interference.


### What Causes IQ Imbalance
IQ imbalance typically arises in Cartesian transmitters and receivers, especially in direct-conversion architectures. The main sources include:
  - Amplitude imbalance: Unequal gain in I and Q paths.
  - Phase imbalance: Deviation from the ideal 90° phase shift between I and Q.
  - DC offset: Bias differences causing carrier leakage.
These imperfections stem from mismatched mixers, amplifiers, filters, or layout asymmetries in RF circuits.

### Effects on Signal Quality
- Constellation distortion: Especially visible in QPSK and 16-QAM, where ideal points become skewed.
-	Carrier leakage: DC offset causes leakage at the carrier frequency, interfering with the desired signal.
-	Image interference: In direct-conversion receivers, imbalance introduces unwanted mirror signals.
-	Inter-Carrier Interference (ICI): In OFDM systems, imbalance causes data leakage between subcarriers.

### Compensation Techniques
- Digital pre-distortion: Applies inverse imbalance to correct the signal.
- Calibration routines: Use known patterns to estimate and correct gain/phase errors.
- DC bias tuning: Adjusts offsets to minimize carrier leakage.
- Adaptive algorithms: Continuously track and correct imbalance during operation.

### PAM4
For PAM4 systems affected by DC offset and IQ imbalance, adaptive equalization algorithms like SP-LMS and decision feedback equalizers (DFEs) are commonly used to compensate for amplitude, phase, and DC mismatches.

Key Algorithms for PAM4 DC & IQ Imbalance Compensation
- SP-LMS (Sign-Preserving Least Mean Squares) Equalizer
  -	A low-complexity adaptive algorithm tailored for field-deployed PAM4 systems.
  -	Compensates IQ amplitude and phase imbalance by estimating tap coefficients.
  -	Reduces computational load compared to traditional LMS methods.
  -	Especially effective in coherent detection setups.
- Magnitude-Assisted Decision Feedback Equalizer (MA-DFE)
  -	Uses signal amplitude to construct an error function.
  -	Robust to carrier phase noise, eliminating the need for separate phase recovery.
  -	Effective in compensating nonlinear impairments and DC offset.
  -	Demonstrated performance: 80 Gb/s over 25 km SSMF with 27 dB link budget.
- Phase-Assisted DFE (PA-DFE)
  -	Incorporates phase into the error function for enhanced compensation.
  -	Outperforms MA-DFE in scenarios with severe impairments like SOA gain saturation.
  -	Achieves up to 29 dB link budget, making it ideal for high-performance PAM4 links.

<!-- radar_algo.ipynb, markdown cell 4 -->
## 4. ARRAY MANIFOLD & STEERING VECTORS - THEORY

### Fundamental Concept: What Is an Array Manifold?

**Array Manifold** is the **mathematical relationship** between:
- **Direction of arrival (DoA)** of an incoming signal, and
- **Phase differences** observed across antenna elements due to propagation delay

**Why it matters:** The manifold tells us how to **steer** an array to receive signals from a specific direction with **constructive interference**.

### Geometric Setup: Uniform Linear Array (ULA)

**Configuration:**
- $M$ antennas spaced uniformly at distance $d$ (typically $d = \lambda/2$ or $\lambda$)
- Signal arrives at angle $\theta$ from broadside (0° = perpendicular to array)
- Wavelength: $\lambda = c/f$ (speed of light / frequency)

**Propagation delay model:**
At antenna $m$, the signal from DoA $\theta$ arrives with **time delay**:
$$\tau_m(\theta) = \frac{m \cdot d}{c} \sin(\theta)$$

The $m$-th antenna receives:
$$x_m(t) = A \cdot e^{j 2\pi f (t - \tau_m(\theta))}$$

where $A$ is amplitude and $f$ is carrier frequency.

### Phase Difference Across Array Elements

**Key insight:** Instead of tracking absolute delays, we observe **phase differences**:

$$\phi_m(\theta) = -2\pi f \cdot \tau_m(\theta) = -2\pi \frac{f \cdot m \cdot d}{c} \sin(\theta)$$

Using wavelength $\lambda = c/f$:
$$\phi_m(\theta) = -2\pi \frac{m \cdot d}{\lambda} \sin(\theta) = -m \cdot 2\pi \frac{d}{\lambda} \sin(\theta)$$

Define **normalized wavenumber**:
$$\psi(\theta) = 2\pi \frac{d}{\lambda} \sin(\theta) = \frac{2\pi d}{\lambda} \sin(\theta)$$

Then:
$$\phi_m(\theta) = -m \cdot \psi(\theta)$$

**Physical interpretation:**
- $\psi(\theta)$ represents the **phase advance** per antenna element
- At broadside ($\theta = 0°$): $\psi = 0$, all elements in phase
- At 90° (endfire): $\psi = 2\pi d/\lambda$, maximum phase sweep

### The Array Manifold Vector (Steering Vector)

**Definition:** The steering vector $\mathbf{a}(\theta)$ contains the **phase response** of each antenna element:

$$\mathbf{a}(\theta) = \begin{bmatrix} 1 \\ e^{-j\psi(\theta)} \\ e^{-j 2\psi(\theta)} \\ \vdots \\ e^{-j(M-1)\psi(\theta)} \end{bmatrix} = \begin{bmatrix} e^{j 0 \cdot \psi} \\ e^{j 1 \cdot \psi} \\ e^{j 2 \cdot \psi} \\ \vdots \\ e^{j(M-1) \cdot \psi} \end{bmatrix}$$

where $\psi(\theta) = 2\pi d \sin(\theta) / \lambda$.

**Compact form:**
$$\mathbf{a}(\theta) = [1, e^{j\psi}, e^{j 2\psi}, \ldots, e^{j(M-1)\psi}]^T$$

This is a **geometric series** of complex exponentials with phase increment $\psi$ per element.

### Beamforming Interpretation

**Goal:** Steer the array to "point" at angle $\theta_0$.

**Method:** Apply **conjugate of steering vector** to array output:
$$\mathbf{w} = \mathbf{a}^*(\theta_0)$$

**Result:** Output signal at angle $\theta_0$:
$$y = \mathbf{w}^H \mathbf{x} = \mathbf{a}^H(\theta_0) \mathbf{x}$$

**Physics:** Multiplying by $e^{-j m \psi(\theta_0)}$ applies **phase shift** that compensates the propagation delay, causing **constructive interference** in direction $\theta_0$.

### Array Manifold Properties

**1. Magnitude (All Ones)**
$$|\mathbf{a}(\theta)|_m = 1 \text{ for all } m$$
The manifold is **normalized**: each element has unity gain.

**2. Orthogonality at Different Angles**
For angles $\theta_1 \neq \theta_2$:
$$\mathbf{a}^H(\theta_1) \mathbf{a}(\theta_2) \approx 0 \text{ (if sufficiently different)}$$

**Proof:**
$$\mathbf{a}^H(\theta_1) \mathbf{a}(\theta_2) = \sum_{m=0}^{M-1} e^{-j(m\psi_1 - m\psi_2)} = \sum_{m=0}^{M-1} e^{-jm(\psi_1 - \psi_2)}$$

This is a geometric series:
$$= \frac{1 - e^{-jM(\psi_1 - \psi_2)}}{1 - e^{-j(\psi_1 - \psi_2)}}$$

When $\psi_1 \neq \psi_2$, this sums to **small values** (denominator ≠ numerator).

**Implication:** Signals from different directions have **nearly orthogonal** projections on array manifold.

**3. Ambiguity (Aliasing)**
Phase uniqueness is limited to:
$$-\pi \leq \psi(\theta) \leq \pi$$

If $d > \lambda/2$, signals from different angles produce the same phase pattern (**spatial aliasing**). This is why $d = \lambda/2$ is standard.

### Multi-Dimensional Signal Model

**Receive signal at array:**
$$\mathbf{x}(t) = \sum_{k=1}^{K} s_k(t) \cdot \mathbf{a}(\theta_k) + \mathbf{n}(t)$$

where:
- $K$: Number of incoming signals
- $s_k(t)$: Signal waveform from source $k$
- $\mathbf{a}(\theta_k)$: Manifold vector for direction $\theta_k$
- $\mathbf{n}(t)$: Additive noise

**Snapshot (frequency-domain)**
At frequency bin $f$:
$$\mathbf{X}_f = \sum_{k=1}^{K} S_k(f) \cdot \mathbf{a}(\theta_k, f) + \mathbf{N}(f)$$

where manifold depends on both **angle and frequency**.

### 2D Array Considerations

**Planar array (e.g., 2D grid of antennas):**

Steering vector becomes:
$$\mathbf{a}(\theta, \phi) = \mathbf{a}_x(\theta, \phi) \otimes \mathbf{a}_y(\theta, \phi)$$

where:
- $\theta$: Azimuth angle
- $\phi$: Elevation angle
- $\otimes$: Kronecker product

**2D manifold advantage:** Can localize in **both azimuth and elevation**, enabling 3D imaging.

### Connection to Other Sections

- **Clutter Cancellation:** Uses manifolds to form notches at clutter direction
- **STAP:** Manifold represents both **spatial** (array) and **temporal** (Doppler) steering
- **Beamforming:** Applies weights to manifold for adaptive directivity
- **Direction Finding:** Searches for manifold vectors matching received data

<!-- radar_algo.ipynb, markdown cell 6 -->
## 5. CLUTTER CANCELLATION - FUNDAMENTALS

### What Is Clutter and Why Remove It?

**Definition:** **Clutter** is undesired radar echo from non-target objects:
- **Ground clutter:** Reflections from terrain, buildings, trees
- **Sea clutter:** Reflections from water surface (waves, foam)
- **Weather clutter:** Reflections from rain, snow, hail
- **Multipaths:** Reflections from structures that mask targets

**Power problem:** Clutter power can be **1000x or more** stronger than target signals:
- Target RCS (Radar Cross Section): ~5 m² (aircraft)
- Ground RCS: Enormous (cities cover many km²)
- **Result:** Targets "disappear" in clutter without cancellation

**Detection condition (without clutter rejection):**
$$\text{SNR}_{\text{received}} = \frac{P_{\text{target}}}{P_{\text{clutter}} + P_{\text{noise}}} \ll 1$$

**With effective clutter cancellation:**
$$\text{SNR}_{\text{effective}} = \frac{P_{\text{target}}}{P_{\text{noise only}}} >> 1$$

**Clutter rejection ratio (CRR):** Typically 30-60 dB for effective systems.

### Clutter Characteristics

**1. Spatial Structure**
- Clutter arrives from **specific directions** (not everywhere)
- Ground clutter: Concentrated around **broadside** or **near-grazing angles**
- Sea clutter: Concentrated at **sea surface** direction
- **Key insight:** Different spatial signature from targets

**2. Doppler Structure**
- **Stationary clutter:** Zero Doppler (if radar is stationary)
- **Moving clutter:** Non-zero Doppler (if radar platform moves or clutter moves)
- **Spread:** Clutter occupies a **Doppler "notch"** around zero (or platform velocity)
- **Width:** Determined by clutter patch size and radar dwell time
- **Targets:** Different Doppler (moving at different velocity than platform)

**3. Temporal Correlation**
- Clutter is **slowly varying** (quasi-static)
- Can be estimated on **training data** (clutter-only pulses)
- Predictable, unlike noise (which is random)

### Clutter Model

**Received signal (single pulse):**
$$x(t) = s_{\text{target}}(t) + c(t) + n(t)$$

where:
- $s_{\text{target}}(t) = A \cdot e^{j 2\pi f_d t}$ (Doppler-shifted target, $f_d = 2v/\lambda$)
- $c(t)$ = clutter (slow-varying, mostly at $f = 0$ for stationary radar)
- $n(t)$ = thermal noise (white, complex Gaussian)

**In frequency domain (after FFT):**
$$X[k] = S[k] + C[k] + N[k]$$

where $k$ is frequency bin. Target occupies bin $k_d$, clutter mostly in bins around $k = 0$.

**In 2D (spatial + Doppler):**
At antenna $m$, pulse $l$:
$$x_{m,l}(t) = s_{m,l}(t) + c_{m,l}(t) + n_{m,l}(t)$$

Clutter has both **spatial structure** (across array) and **Doppler structure** (across pulses).

### Clutter Covariance Matrix

**For $M$ antennas and $L$ pulses**, stack signals:
$$\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_L] \quad \text{(M × L matrix)}$$

**Clutter covariance:**
$$\mathbf{R}_c = \mathbb{E}[\mathbf{c} \mathbf{c}^H]$$

**Key properties:**
- **Low-rank:** Clutter occupies few spatial/Doppler modes
- **Structured:** Not white noise; contains correlations
- **Predictable:** Can estimate from training data

**Rank** is typically much smaller than $M \times L$, enabling effective cancellation via **subspace techniques**.

### Clutter Cancellation Methods

#### **Method 1: Spatial Nulling (Single Pulse)**
Remove clutter by creating a **null** in the array response at clutter direction $\theta_c$:
$$\mathbf{w} = \text{constraint such that } \mathbf{a}^H(\theta_c) \mathbf{w} = 0$$

**Result:** Array responds to all directions **except** clutter direction.

**Limitation:** Only works if clutter arrives from known direction (usually true for ground clutter).

#### **Method 2: Doppler Filtering (Pulse Train)**
Apply **high-pass filter** in Doppler domain to remove zero-Doppler clutter:

$$H(z) = 1 - z^{-1} = 1 - e^{-j 2\pi f_d T}$$

where $T$ is pulse interval and $f_d$ is Doppler frequency.

**Result:** Clutter (at $f_d = 0$) is attenuated; targets (at $f_d \neq 0$) pass through.

**Limitation:** Stationary targets (Doppler ≈ 0) appear as clutter.

#### **Method 3: Least Mean Squares (LMS) Adaptive Filtering**
**Principle:** Learn clutter subspace from **training data** and subtract it.

**Setup:**
- Training data: $L$ pulses containing **only clutter** (no target)
- Reference: Clutter estimate $\hat{c}(t) = \mathbf{w}^H \mathbf{x}_{\text{ref}}(t)$

**LMS algorithm:**
$$\mathbf{w}_{n+1} = \mathbf{w}_n + \mu \cdot e_n \cdot \mathbf{x}_n$$

where:
- $e_n = x_n - \hat{c}_n$ = error (target + residual clutter)
- $\mu$ = step size (convergence rate)
- $\mathbf{x}_n$ = received signal (training pulse)

**Result:** $\mathbf{w}$ learns to extract clutter; output $e_n$ becomes target-only.

**Advantage:** Adaptive; handles time-varying clutter.

#### **Method 4: Principal Component Analysis (PCA)**
**Principle:** Identify and remove dominant clutter modes.

**Procedure:**
1. Form covariance matrix: $\mathbf{R} = \mathbf{X} \mathbf{X}^H$
2. Eigendecompose: $\mathbf{R} = \mathbf{U} \boldsymbol{\Lambda} \mathbf{U}^H$
3. Clutter spans **$r$ dominant eigenvectors** (those with largest eigenvalues)
4. Projection onto target subspace (orthogonal to clutter):
$$\mathbf{P}_{\perp} = \mathbf{I} - \mathbf{U}_r \mathbf{U}_r^H$$
5. Clutter-suppressed output:
$$\mathbf{x}_{\text{clean}} = \mathbf{P}_{\perp} \mathbf{x}$$

**Advantage:** Optimal if clutter truly low-rank; interpretable.

**Limitation:** Requires accurate rank estimation; computationally heavier.

#### **Method 5: Blind Estimation (Whitening + Thresholding)**
**Principle:** Clutter has **structure** (correlated); noise is **white** (uncorrelated).

**Procedure:**
1. Estimate noise covariance from **off-clutter** regions
2. Whiten received signal: $\mathbf{y} = \mathbf{R}_n^{-1/2} \mathbf{x}$
3. Threshold small coefficients (these are noise + residual clutter)
4. Reconstruction from large coefficients (target signal)

**Advantage:** No training data needed; unsupervised.

### Performance Metrics

**1. Clutter Rejection Ratio (CRR)**
$$\text{CRR} = \frac{P_{\text{clutter in}} }{P_{\text{clutter out}}} \quad \text{[dB]}$$

Typical: 40-60 dB for well-designed systems.

**2. Signal Retention**
$$\text{Target Loss} = \frac{P_{\text{target out}}}{P_{\text{target in}}} = 1 - \frac{P_{\text{clutter}}}{P_{\text{target}} + P_{\text{clutter}}}$$

Want to maximize target retention while canceling clutter.

**3. SINR (Signal-to-Interference-plus-Noise Ratio)**

Before cancellation:
$$\text{SINR}_{\text{in}} = \frac{P_{\text{target}}}{P_{\text{clutter}} + P_{\text{noise}}}$$

After cancellation:
$$\text{SINR}_{\text{out}} = \frac{P_{\text{target, residual}}}{P_{\text{clutter, residual}} + P_{\text{noise}}}$$

**Improvement:** $\frac{\text{SINR}_{\text{out}}}{\text{SINR}_{\text{in}}} \approx \text{CRR}$ (ideally).

### Practical Implementation Considerations

1. **Adaptive vs. Fixed:** Fixed filters are faster but less flexible; adaptive learns clutter variations
2. **Training data:** Must have clutter-only intervals (gaps between target events)
3. **Clutter steering:** Must know or estimate clutter direction/Doppler
4. **Target masking:** Risk of canceling weak targets if they overlap with clutter spatially or in Doppler
5. **Processing gain:** Combining multiple pulses + antenna channels increases CRR

<!-- radar_algo.ipynb, markdown cell 8 -->
## 6. SPACE-TIME ADAPTIVE PROCESSING (STAP) - THEORY

### The Problem: Why Spatial + Temporal Processing?

**Limitation of spatial-only beamforming:**
- Removes clutter in **one direction** but may pass clutter at slightly different angles
- Doesn't exploit **Doppler** to distinguish targets from clutter

**Limitation of Doppler-only filtering:**
- High-pass filters remove **zero-Doppler** clutter but are uniform across array
- Doesn't adapt to **spatial clutter variation** across antenna elements

**Solution: STAP**
- **Spatial:** Uses array antenna pattern
- **Temporal (Doppler):** Uses pulse-to-pulse variations
- **Adaptive:** Learns optimal weights from data
- **Result:** Superior clutter rejection in **both dimensions**

### STAP Fundamental Model

**Received signal at antenna $m$, pulse $l$:**
$$x_{m,l} = s_{m,l}^{\text{target}} + c_{m,l}^{\text{clutter}} + n_{m,l}^{\text{noise}}$$

**Stack into vector:** For $M$ antennas and $L$ pulses, form the **STAP snapshot**:
$$\mathbf{x} = [x_{1,1}, x_{2,1}, \ldots, x_{M,1}, x_{1,2}, \ldots, x_{M,L}]^T \quad \text{(ML × 1 vector)}$$

**Signal model (simplified):**
$$s_{m,l} = \alpha \cdot e^{j 2\pi f_d l T_p} \cdot e^{j 2\pi d \sin(\theta) m / \lambda}$$

where:
- $\alpha$: Target amplitude
- $f_d$: Doppler frequency (2v/λ, where v is radial velocity)
- $T_p$: Pulse interval
- $\theta$: Direction of arrival
- $d$: Antenna spacing
- $\lambda$: Wavelength

### The Space-Time Steering Vector

**Kronecker product formulation:**

The target signal at angle $\theta$ and Doppler $f_d$ is described by the **space-time manifold**:
$$\mathbf{a}_{\text{ST}}(\theta, f_d) = \mathbf{a}_{\text{space}}(\theta) \otimes \mathbf{a}_{\text{time}}(f_d)$$

where:
- **Spatial manifold:** $\mathbf{a}_{\text{space}}(\theta) = [1, e^{j 2\pi d \sin(\theta) / \lambda}, \ldots, e^{j 2\pi (M-1) d \sin(\theta) / \lambda}]^T$
- **Temporal manifold:** $\mathbf{a}_{\text{time}}(f_d) = [1, e^{j 2\pi f_d T_p}, \ldots, e^{j 2\pi (L-1) f_d T_p}]^T$

**Interpretation:**
- Each **spatial element** oscillates at **Doppler frequency** $f_d$
- All spatial elements have **same Doppler**, but different **phases due to angle $\theta$**
- Total dimensions: $M \times L$ (space-time cells)

### STAP Filter Design

**Goal:** Design weight vector $\mathbf{w}$ (length $ML$) to **maximize SINR**:

$$\text{SINR} = \frac{|\mathbf{w}^H \mathbf{a}_{\text{ST}}(\theta, f_d)|^2}{\mathbf{w}^H \mathbf{R}_{\text{clutter}} \mathbf{w}}$$

**Optimal solution (Wiener filter):**
$$\mathbf{w}_{\text{opt}} = \frac{\mathbf{R}^{-1} \mathbf{a}_{\text{ST}}}{\mathbf{a}_{\text{ST}}^H \mathbf{R}^{-1} \mathbf{a}_{\text{ST}}}$$

where $\mathbf{R} = \mathbb{E}[\mathbf{x} \mathbf{x}^H]$ is the **space-time covariance matrix** (size $ML \times ML$).

### Covariance Matrix Estimation

**Diagonal structure (homogeneous clutter assumption):**

If clutter is **homogeneous** (same statistics everywhere), covariance factors as:
$$\mathbf{R} = \mathbf{R}_{\text{temporal}} \otimes \mathbf{R}_{\text{spatial}}$$

**Benefit:** Reduces parameters from $\mathcal{O}((ML)^2)$ to $\mathcal{O}(M^2 + L^2)$.

**From data:**
$$\mathbf{R}_{\text{spatial}} = \frac{1}{L} \sum_{l=1}^{L} \mathbf{x}_l \mathbf{x}_l^H \quad \text{(M × M)}$$

$$\mathbf{R}_{\text{temporal}} = \frac{1}{M} \sum_{m=1}^{M} \mathbf{x}_{:,m} \mathbf{x}_{:,m}^H \quad \text{(L × L)}$$

where $\mathbf{x}_{:,m}$ is the $m$-th antenna's pulse train.

### Clutter Nulling in Space-Time

**Classic result:** Under certain conditions, STAP creates **joint nulls** in angle-Doppler space.

**Ambiguity function:**
$$\chi(\theta, f_d) = \mathbf{w}^H \mathbf{a}_{\text{ST}}(\theta, f_d)$$

**Ideal response:**
- $\chi(\theta_{\text{target}}, f_d^{\text{target}}) = 1$ (pass target)
- $\chi(\theta_{\text{clutter}}, f_d = 0) = 0$ (null clutter)
- $\chi(\theta_{\text{other}}, f_d^{\text{other}}) \approx 0$ (suppress other interference)

**Degrees of freedom (DOF):**
- $M$ antennas + $L$ pulses = $M \times L$ DOF total
- Can create up to $ML - 1$ independent **nulls** (one DOF used for signal steering)
- Typical: $M = 4, L = 64 \Rightarrow 256$ total DOF $\Rightarrow$ can null 255 clutter components

### STAP Training & Adaptation

**Training-based STAP:**

1. **Collect training data:** $L$ pulses with $M$ antennas, containing **only clutter** (no target)
2. **Estimate covariance:** $\mathbf{R} = \frac{1}{L} \sum_{l} \mathbf{x}{\text{train},l} \mathbf{x}_{\text{train},l}^H$
3. **Design filter:** $\mathbf{w} = \mathbf{R}^{-1} \mathbf{a}_{\text{ST}} / (\mathbf{a}_{\text{ST}}^H \mathbf{R}^{-1} \mathbf{a}_{\text{ST}})$
4. **Apply to test data:** $y = \mathbf{w}^H \mathbf{x}$

**Adaptive STAP (continuous):**

- Update covariance **every pulse** with a **forgetting factor**:
$$\mathbf{R}_{n} = \lambda \mathbf{R}_{n-1} + (1-\lambda) \mathbf{x}_n \mathbf{x}_n^H$$
- Recompute weights periodically
- **Cost:** Higher complexity, but handles **time-varying clutter**

### Computational Complexity

**Challenge:** Inverting $ML \times ML$ matrix is expensive.

**Solutions:**

1. **Kronecker structure:** If $\mathbf{R} = \mathbf{R}_T \otimes \mathbf{R}_S$, then:
$$\mathbf{w} = (\mathbf{R}_T^{-1} \otimes \mathbf{R}_S^{-1}) \mathbf{a}_T \otimes \mathbf{a}_S$$
Reduces complexity from $\mathcal{O}((ML)^3)$ to $\mathcal{O}(M^3 + L^3)$.

2. **Reduced-dimension STAP:** Subsample in Doppler or angle dimension

3. **Beamspace STAP:** Transform to beamspace (reduced DOF) before STAP

### Practical STAP Performance

**Achievable SINR Improvement:**
$$\text{SINR}_{\text{out}} / \text{SINR}_{\text{in}} = ML / (1 + \text{CRR loss})$$

Typically: **40-70 dB improvement** over conventional Doppler filtering.

**SNR Loss (due to finite training data):**
- With $N_{\text{train}}$ training pulses: $\text{SNR loss} \propto ML / N_{\text{train}}$
- Need $N_{\text{train}} \geq 1.5 \times ML$ for acceptable performance

**Degrees of freedom loss:**
- $ML$ total DOF
- 1 DOF for signal steering
- $ML - 1$ DOF for nulling clutter/interference

### Limitations & Extensions

**Limitations:**
- Assumes **homogeneous clutter** (reality: clutter varies spatially)
- Assumes **known target parameters** ($\theta, f_d$)
- Finite training data causes **signal suppression** (wants target DOF)
- Very high computational cost

**Extensions:**
- **Heterogeneous STAP:** Accounts for non-uniform clutter statistics
- **Parametric STAP:** Models clutter as low-rank (fewer parameters to estimate)
- **Target-aided:** Uses previous detections to self-generate training data
- **Joint detection/estimation:** Simultaneously estimates parameters and detects targets

### Connection to Other Sections

- **Array Manifold:** Spatial component of ST steering vector
- **Doppler:** Temporal component, encodes target velocity
- **Clutter Cancellation:** STAP is advanced form; LMS is simplified 1D version
- **Beamforming:** STAP generalizes single-beam adaptation to multiple beams simultaneously

<!-- radar_algo.ipynb, markdown cell 10 -->
## 7. RANGE MIGRATION & MOTION COMPENSATION - THEORY

### The Problem: Why Does Range Change?

**Classic assumption (stationary radar & target):** Target range is **constant** across pulses.

**Reality (moving platforms):**
- **Airborne/maritime radar:** Platform moves at ~100-500 m/s
- **Target:** Moves at ~100-500 m/s
- **Relative motion:** Causes target range to **change every pulse**
- **Effect:** Target appears to "migrate" across range bins (coherent processing interval, CPI)

### Geometric Basis of Range Migration

**Setup:**
- Radar at position $R_0$ at time $t=0$
- Target at position $\mathbf{r}_{\text{target}}$
- **Radar velocity:** $\mathbf{v}_{\text{radar}}$
- **Target velocity:** $\mathbf{v}_{\text{target}}$

**Range at pulse $l$:**
$$r_l = |\mathbf{r}_{\text{target}} + (l \cdot T_p) \mathbf{v}_{\text{target}} - (R_0 + (l \cdot T_p) \mathbf{v}_{\text{radar}})|$$

**Relative velocity (radial):**
$$v_r = \frac{d r}{dt} = \frac{1}{r} (\mathbf{r}_{\text{target}} - \mathbf{r}_{\text{radar}}) \cdot (\mathbf{v}_{\text{target}} - \mathbf{v}_{\text{radar}})$$

**Range at pulse $l$ (linear approximation):**
$$r_l \approx r_0 + v_r \cdot l \cdot T_p + \frac{1}{2} a_r \cdot (l \cdot T_p)^2 + \ldots$$

where:
- $r_0$: Initial range (pulse 0)
- $v_r$: Radial velocity (causes **Doppler shift**)
- $a_r$: Radial acceleration (causes **range walk**)

### Quantifying Range Walk

**Example:** Airborne radar chasing aircraft:
- Radar velocity: 150 m/s
- Target velocity: 200 m/s
- Relative velocity: $v_r = 50$ m/s (closing)
- Pulse interval: $T_p = 0.001$ s
- CPI length: $L = 128$ pulses → $T_{\text{CPI}} = 0.128$ s

**Range change across CPI:**
$$\Delta r = v_r \cdot T_{\text{CPI}} = 50 \times 0.128 = 6.4 \text{ m}$$

**Range bin size:** $\Delta r_{\text{bin}} = c T_s / 2 = 3 \times 10^8 \times 10^{-6} / 2 = 150$ m (assuming 1 µs sampling)

**Migration in range bins:** $6.4 / 150 = 0.043$ bins ≈ **negligible**

**But:** With **higher pulse rate** or **longer CPI**, range walk can be **multiple bins**, causing:
- **Loss of Doppler resolution** (target spreads across multiple Doppler bins)
- **Reduction in coherent processing gain** (integration loss)

### The Four Phases of Target Motion

**Phase 1: Constant radial velocity (linear range change)**
$$r_l = r_0 + v_r \cdot l \cdot T_p$$

**Effect on signal:**
$$s_l(t) = A \cdot e^{j 2\pi f_c (t - 2r_l/c)} = A \cdot e^{j 2\pi f_c t} \cdot e^{-j 4\pi f_c r_l/c}$$

The **phase** at the target range bin changes linearly (Doppler).

**Phase 2: Acceleration in range (quadratic change)**
$$r_l = r_0 + v_r \cdot l \cdot T_p + \frac{1}{2} a_r (l \cdot T_p)^2$$

**Effect:** Adds **quadratic phase** across pulses; degrades coherence.

**Phase 3: Curvature (range resolution cell changes)**
$$\Delta r_l = |\mathbf{r}_{\text{target},l}| - |\mathbf{r}_{\text{radar},l}|$$

Target crosses from one **range resolution cell** to an adjacent one.

**Phase 4: Aperture geometry effects**
In **SAR (Synthetic Aperture Radar)** imaging, range walk causes the target to occupy multiple azimuth cells; must be corrected.

### Impact on Range-Doppler Map

**Without compensation:**
1. Target signal spreads across **multiple Doppler bins** (loss of coherent gain)
2. **SNR degrades** by up to 3-4 dB
3. **Detection probability** drops significantly
4. **Resolution** in angle/Doppler worsens

**Example:** With $L = 128$ pulses:
- Ideal Doppler bins: 128
- With range walk: Effective bins used: ~100 (27% loss)
- SNR loss: $10 \log_{10}(100/128) = -1.07$ dB

### Compensation Strategies

#### **Strategy 1: Doppler-Based Range Compensation**

**Principle:** Use **estimated Doppler** to predict and correct for range walk.

**Procedure:**
1. Compute **coarse Doppler** estimate (FFT over $L$ pulses)
2. From Doppler, estimate **radial velocity:** $v_r = f_d \cdot \lambda / 2$
3. Predict range at each pulse: $\hat{r}_l = r_0 + v_r \cdot l \cdot T_p$
4. **Range-align** each pulse to common range reference:
$$s_{\text{aligned}}(l) = s(l) \cdot e^{j 4\pi f_c (\hat{r}_l - r_0) / c}$$

**Result:** All $L$ pulses now phase-coherent; full coherent gain recovered.

**Complexity:** Low (requires only Doppler estimation and phase correction).

#### **Strategy 2: Keystone Transform (Frequency Warping)**

**Principle:** Map **range-varying data** to **constant-range space** before FFT.

**Mapping:**
$$\tilde{s}(l, \tau') = s(l, \tau - \Delta\tau_l)$$

where $\Delta\tau_l = 2 r_l / c$ is **time-varying delay** and $\tau'$ is a **corrected time axis**.

**Effect:** Converts range-walk into a **frequency shift** (easier to compensate).

**Mathematical basis:**
$$\tilde{S}(l, f) = S(l, f) \cdot e^{j 2\pi f \Delta\tau_l / \tau_{\text{ref}}}$$

After FFT in range, Doppler bins align correctly.

**Complexity:** Moderate (requires frequency interpolation).

#### **Strategy 3: Matched Filtering with Chirp Correction**

**Principle:** Design matched filter that accounts for **quadratic phase** (acceleration).

**Matched filter for motion:**
$$h(n) \propto e^{j \pi (a_r c T_s^2 / f_c) n^2}$$

where $a_r$ is estimated acceleration.

**Result:** Coherent pulse train processing even with acceleration.

**Complexity:** Moderate (parameter estimation required).

#### **Strategy 4: Autofocus (Blind Compensation)**

**Principle:** Iteratively estimate and correct range walk **without** prior velocity knowledge.

**Algorithm:**
1. Form **range-Doppler map** with FFT
2. Find **strongest bin** (likely target)
3. Measure **phase deviation** across pulses
4. Estimate **velocity/acceleration** from phase variation
5. Apply correction
6. Iterate until convergence

**Advantage:** Autonomous, handles unknown motion.

**Disadvantage:** Requires strong target (SNR > 10 dB typical).

### Mathematical Description of Phase Correction

**Signal without correction:**
$$s_l(n) = A \cdot e^{j 2\pi (f_c + f_d) n T_s} \cdot e^{-j 4\pi f_c r_l / c}$$

where $r_l = r_0 + v_r l T_p$ includes range walk.

**Phase at pulse $l$:**
$$\phi_l(n) = 2\pi f_c n T_s + 2\pi f_d n T_s - 4\pi f_c (r_0 + v_r l T_p) / c$$

**Quadratic term (from range walk):**
$$\phi_{\text{walk}} = -4\pi f_c v_r l T_p / c = -2\pi \frac{f_d c}{c/2 \lambda} l T_p = -2\pi f_d l T_p$$

Wait—this **IS the Doppler phase**, so natural Doppler processing already removes linear range walk!

**Residual errors:** Only **higher-order terms** (acceleration, curvature) remain after Doppler correction.

### Practical Scenarios

**Scenario 1: Stationary Radar, Moving Target**
- Range walk: Only radial velocity component
- Compensation: Doppler correction sufficient
- SNR loss: Minimal if CPI properly matched to velocity

**Scenario 2: Moving Radar (Platform), Stationary Target (Ground)**
- Range walk: Due to radar motion (often significant in SAR)
- Compensation: Must estimate platform velocity/acceleration
- SNR loss: Moderate without compensation

**Scenario 3: Non-Linear Motion (Maneuvering Target)**
- Range walk: Includes acceleration term
- Compensation: Requires higher-order phase correction
- SNR loss: Significant without compensation; order of **3-6 dB**

### Connection to Other Sections

- **Range-Doppler Map:** Shows both range bins and Doppler (range walk spreads target in Doppler)
- **STAP:** Incorporates range-motion in space-time steering
- **Matched Filtering:** Coherent processing assumes constant range; must precompensate
- **SAR (Synthetic Aperture Radar):** Range migration is dominant correction factor

<!-- radar_algo.ipynb, markdown cell 11 -->
## Range Doppler Map Target
A Range-Doppler Map (RDM) is a fundamental radar visualization that shows how reflected signals vary across range bins (distance) and Doppler bins (velocity). It's used to detect and track moving targets by identifying peaks in this 2D space.

### What Is a Range-Doppler Map?
An RDM plots signal power or amplitude as a function of:
- Range: Distance to the target, derived from time delay.
- Doppler: Relative velocity, derived from frequency shift.
Each pixel in the map represents the strength of a reflection from a specific range and velocity. Targets appear as bright spots, while clutter and noise are typically lower in intensity.

### Advanced Enhancements
- Windowing: Apply Hamming or Kaiser windows to reduce sidelobes.
- CFAR detection: Automatically detect targets in noisy RDMs.
- STAP filtering: Suppress clutter before Doppler processing.
- Range migration correction: For moving targets that shift across bins.

<!-- radar_algo.ipynb, markdown cell 13 -->
## 8. RANGE-DOPPLER MAP & TARGET DETECTION - THEORY

### Fundamental Concept: Joint Range-Doppler Processing

**Problem:** A single pulse tells us **range** but **not velocity**. Multiple pulses tell us **Doppler (velocity)** but lose **range precision**.

**Solution:** **Range-Doppler map** = **2D matched filter** that simultaneously:
- Detects **range** (via pulse compression in **delay domain**)
- Detects **Doppler/velocity** (via coherent integration in **pulse domain**)
- Maximizes **SNR** for targets with known range and velocity

### The Radar Signal Model

**Transmitted pulse (single pulse):**
$$s_{\text{tx}}(t) = e^{j 2\pi f_c t} \cdot w(t)$$

where:
- $f_c$: Carrier frequency
- $w(t)$: Pulse envelope (rectangular, chirp, etc.)

**Received signal (single pulse from target at range $r$, Doppler shift $f_d$):**
$$r_{\text{rx}}(t) = A \cdot s_{\text{tx}}(t - 2r/c) \cdot e^{j 2\pi f_d t} + n(t)$$

**Explanation:**
- $(t - 2r/c)$: **Range delay** (two-way: radar → target → radar)
- $e^{j 2\pi f_d t}$: **Doppler shift** (moving target)
- $A$: Attenuation (decay with range)
- $n(t)$: Thermal noise

### Pulse Train Model (Multiple Pulses)

**Pulse train (coherent bursts across $L$ pulses):**
$$r_{\text{rx}}(l, t) = A \cdot e^{j 2\pi f_c (t - 2r/c)} \cdot e^{j 2\pi f_d l T_p} \cdot w(t - 2r/c) + n(l, t)$$

where:
- $l = 0, 1, \ldots, L-1$: Pulse index
- $T_p$: Pulse repetition interval (PRI)
- $e^{j 2\pi f_d l T_p}$: **Pulse-to-pulse phase shift** due to Doppler

**Key insight:** Doppler creates **cumulative phase rotation** across pulses.

### Range Compression (Matched Filtering in Delay)

**Matched filter for transmitted pulse:**
$$h_r(t) = s^*_{\text{tx}}(-t) = e^{-j 2\pi f_c t} \cdot w^*(-t)$$

**Range-compressed signal:**
$$z_r(l, \tau) = \int r_{\text{rx}}(l, t) \cdot h_r(t - \tau) dt$$

**Output:** A **peak** at delay $\tau = 2r/c$ (corresponding to target range $r$).

**Range resolution:**
$$\Delta r = \frac{c}{2 B}$$

where $B$ is the **signal bandwidth** (larger $B$ → better resolution).

**Example:**
- Rectangular pulse, 1 µs duration: $B = 1$ MHz → $\Delta r = 150$ m
- Chirp pulse, 10 µs with 10 MHz bandwidth: $B = 10$ MHz → $\Delta r = 15$ m

### Doppler Compression (Matched Filtering in Pulse Dimension)

**Matched filter for Doppler shift (FFT across pulses):**

After range compression, focus on one range bin $\tau = 2r/c$ containing target signal.

**Over $L$ pulses, the signal is:**
$$z(l) = A \cdot e^{j 2\pi f_d l T_p} + n(l)$$

**Apply DFT (Doppler filter bank):**
$$Z(k) = \sum_{l=0}^{L-1} z(l) \cdot e^{-j 2\pi k l / L}$$

**Peak at Doppler bin:**
$$k_d = \frac{f_d L T_p}{1} = f_d \cdot L T_p$$

**Doppler resolution:**
$$\Delta f = \frac{1}{L T_p}$$

**Example:**
- $L = 128$ pulses, $T_p = 1$ ms → $L T_p = 0.128$ s
- $\Delta f = 7.8$ Hz
- With $\lambda = 0.03$ m (10 GHz): $\Delta v = \Delta f \cdot \lambda / 2 = 0.12$ m/s

### The 2D Range-Doppler Map

**Procedure:**

1. **Form pulse-train matrix:** $\mathbf{R}(l, n)$ where $l$ is pulse index, $n$ is sample index in range
2. **Range compression (per column):** Apply matched filter on each pulse
   $$\mathbf{R}_{\text{comp}}(l, n) = \text{IFFT}[\mathbf{R}(l, :)]$$
3. **Doppler compression (per row):** Apply FFT across pulses
   $$\text{Map}(k, n) = \text{FFT}[\mathbf{R}_{\text{comp}}(:, n)]$$

**Result:** A **2D array** where:
- **X-axis (horizontal):** Range bin $n$ (or Delay $\tau$)
- **Y-axis (vertical):** Doppler bin $k$ (or Frequency $f_d$)
- **Value (intensity):** $|\text{Map}(k, n)|^2$ ∝ received power

**Visual interpretation:**
- **Stationary targets:** Appear as **vertical lines** (Doppler ≈ 0)
- **Moving targets:** Appear as **peaks** at corresponding Doppler bin
- **Clutter:** Appears as **strong vertical line** at Doppler bin 0 (and nearby bins)
- **Noise:** Appears as **background speckle** (Gaussian-distributed)

### Mathematical Properties of Range-Doppler Map

**1. Ambiguity Function**
The **2D impulse response** is the **ambiguity function**:
$$\chi(\tau, f) = \int s(t) \cdot s^*(t - \tau) \cdot e^{j 2\pi f t} dt$$

This describes:
- How well the radar **distinguishes targets** at different ranges/Dopplers
- **Width** of peaks in range and Doppler
- **Sidelobes** (range and Doppler)

**2. Processing Gain**
**Coherent processing gain (CPG):**
$$\text{CPG} = L \quad \text{(number of pulses)}$$

In dB: $\text{CPG}_{\text{dB}} = 10 \log_{10} L$

**Example:** $L = 128$ pulses → **21 dB gain** (SNR improved 128×)

**Incoherent processing gain (noise only):**
$$\text{IPG} = \sqrt{L}$$

(Lower because incoherent integration—noise doesn't add coherently)

**3. Resolution Trade-off**
- **Better range resolution:** Need wide bandwidth (short pulse or large chirp)
- **Better Doppler resolution:** Need long coherent dwell ($L$ large)
- **But:** Longer dwell → more range walk (motion compensation needed)

### Practical Range-Doppler Map Construction

**Algorithm:**
```
Input: Received waveform r(t), pulse train {r_l(t)} for l=0..L-1

1. Match-filter each pulse with transmitted signal
   z_l(n) = IFFT(FFT[r_l(t)] * FFT[h_r(t)])

2. Stack into matrix: Z[l, n]

3. Apply DFT in pulse dimension
   Map[k, n] = FFT(Z[:, n])

4. Compute power: P[k, n] = |Map[k, n]|^2

5. Apply log scale: dB_Map[k, n] = 10 * log10(P[k, n] + noise_floor)

Output: 2D matrix (Range bins) × (Doppler bins)
```

**Key parameters:**
- **Number of range bins:** Determined by waveform bandwidth and ADC sampling rate
- **Number of Doppler bins:** = $L$ (number of pulses)
- **Update rate:** Every $L$ pulses (one full CPI)

### Peak Detection & Target Extraction

**From range-Doppler map to target list:**

**Algorithm:**
1. **Find peaks** (local maxima)
2. **Threshold:** Accept if power $> P_{\text{threshold}}$ (set by false alarm rate)
3. **Estimate location:** Refine peak via parabolic fit (sub-bin accuracy)
4. **Measure amplitude:** Estimate target RCS from peak power
5. **Output:** $(r_{\text{est}}, v_{\text{est}}, \text{amplitude})$ for each target

**Example threshold setting:**
- False alarm rate (FAR): 1 per cell per minute
- In 1 minute, $\approx 10^8$ cells processed
- Per-cell FAR: $10^{-8}$
- Threshold: $P_{\text{th}} = \sigma^2_{\text{noise}} \cdot [-2 \ln(10^{-8})] \approx 37 \sigma^2_{\text{noise}}$

### Connection to Other Sections

- **CFAR:** Adaptive thresholding for the range-Doppler map
- **Range Migration:** Can spread target across multiple Doppler bins; must correct
- **Clutter Cancellation:** Removes the strong line at Doppler = 0
- **Beamforming:** Adds spatial dimension above range-Doppler; becomes 3D map (range, Doppler, angle)
- **Signal Processing:** FFT-based construction relies on fast, efficient frequency analysis

### Ambiguity in Range-Doppler Processing

**Range-Doppler ambiguity:**
$$v_r = f_d \cdot \lambda / 2$$

If $f_d$ is aliased (Doppler folding), velocity appears ambiguous:
$$v_r^{\text{aliased}} = v_r - k \cdot \frac{c}{2 f_r}$$

where $k$ is the aliasing order and $f_r = 1/T_p$ is PRF (Pulse Repetition Frequency).

**Mitigation:**
- Use **multiple PRFs** (stagger pulses)
- Use **longer CPI** (increases unambiguous Doppler range)
- Trade-off: Longer CPI → more coherent gain but more range walk

<!-- radar_algo.ipynb, markdown cell 15 -->
## 9. CONSTANT FALSE ALARM RATE (CFAR) DETECTION - THEORY

### The Detection Problem

**Classic binary hypothesis test:**
$$H_0: \text{Noise only} \quad \text{vs} \quad H_1: \text{Signal + Noise}$$

**Received signal:**
$$x[n] = \begin{cases} n[n] & \text{(hypothesis } H_0) \\ s[n] + n[n] & \text{(hypothesis } H_1) \end{cases}$$

**Optimal detector (Neyman-Pearson):**
$$\Lambda = \frac{p(x|H_1)}{p(x|H_0)} \stackrel{H_1}{\gtrless}_{H_0} \eta$$

where $\eta$ is a **threshold** determined by desired **false alarm rate (FAR)**.

### The Threshold Problem in Radar

**Ideal case:** Noise is **white, stationary, Gaussian** with known variance $\sigma^2$.

**Threshold:** Set $\eta = \sigma^2 \sqrt{-2 \ln(\text{FAR})}$ and accept signals exceeding it.

**Reality:** Radar environment is **non-stationary**:
- **Clutter power varies** with range and angle
- **Noise floor** changes with temperature, time of day, interference
- **Receiver gain** varies automatically (AGC)
- **Signal reflectivity** varies with target aspect angle

**Problem:** Fixed threshold either **misses weak targets** (if set high) or **generates false alarms** (if set low).

**Solution:** **CFAR (Constant False Alarm Rate)** — **Adaptive threshold** that maintains constant FAR despite noise/clutter variations.

### Statistical Foundation

**For complex Gaussian noise:**
$$p_0(x) = \frac{1}{\pi \sigma^2} \exp\left(-\frac{|x|^2}{\sigma^2}\right)$$

**Detection statistic (matched filter output):**
$$T = |x|^2 \sim \sigma^2 \chi^2_2$$

This is **exponentially distributed**: $p(T) = \frac{1}{\sigma^2} e^{-T/\sigma^2}$.

**Threshold for false alarm rate $P_{fa}$:**
$$P_{fa} = \int_{\eta}^{\infty} \frac{1}{\sigma^2} e^{-T/\sigma^2} dT = e^{-\eta/\sigma^2}$$

$$\eta = -\sigma^2 \ln(P_{fa})$$

**Key insight:** Threshold **scales with noise variance** $\sigma^2$.

### Sliding Window CFAR (Cell-Averaging CFAR)

**Architecture:**

```
    [Reference Cells]    [Guard]   [Cell Under Test]   [Guard]    [Reference Cells]
         N cells        M cells          1 cell        M cells          N cells
    <-  <- <- <-  ->   <- ->   |                 |   <- ->    <- <- <- <- ->
```

**Parameters:**
- **Reference cells:** $N$ cells before and after (or around) test cell
- **Guard cells:** $M$ cells separating reference from test (prevents target bleed-in)
- **Test cell:** Single cell under evaluation
- **Total cells:** $2N + 2M + 1$

**Procedure:**

1. **Estimate noise power from reference cells:**
$$\hat{\sigma}^2 = \frac{1}{2N} \sum_{i \in \text{reference}} |x_i|^2$$

(Average power of reference cells)

2. **Compute threshold:**
$$\eta = \alpha \cdot \hat{\sigma}^2$$

where $\alpha$ is a **scaling factor** (determined by desired $P_{fa}$).

3. **Decision:**
$$\text{Declare target if } |x_{\text{test}}|^2 > \eta$$

**Adaptive property:** $\eta$ **automatically adjusts** to local noise/clutter level.

### Threshold Scaling Factor ($\alpha$)

**For complex Gaussian noise (Rayleigh distribution of magnitude):**

With $2N$ reference cells and $M$ guard cells, the **theoretical scaling factor**:
$$\alpha = 2N \cdot [P_{fa}^{-1/(2N)} - 1]$$

**Typical values:**
- $P_{fa} = 10^{-6}$ (1 false alarm per million cells)
- $N = 8$ (16 reference cells)
- $\alpha \approx 5.7$

**In practice:** $\alpha$ is often **tuned empirically** based on system performance.

### Types of CFAR

#### **1. Cell-Averaging CFAR (CA-CFAR)**
**Formula:**
$$\eta = \alpha \cdot \frac{1}{2N} \sum_{i=1}^{2N} x_i$$

**Pros:** Simple, fast, statistically optimal for Gaussian clutter.

**Cons:** Sensitive to strong targets in reference region (can adapt to target power).

#### **2. Ordered Statistic CFAR (OS-CFAR)**
**Procedure:**
1. Sort reference cells: $x_{(1)} \leq x_{(2)} \leq \cdots \leq x_{(2N)}$
2. Select $k$-th largest (typically $k = 0.5 \times 2N$, the median)
$$\eta = \alpha \cdot x_{(k)}$$

**Pros:** Robust to targets in reference cells; handles non-Gaussian clutter better.

**Cons:** Slightly more complex (sorting required).

#### **3. Censored Mean CFAR (CM-CFAR)**
**Procedure:**
1. Set threshold $T_c$ based on nominal noise level
2. Average only cells below $T_c$ (censor outliers)
$$\eta = \alpha \cdot \frac{1}{N'} \sum_{i: x_i < T_c} x_i$$

where $N'$ is number of cells below $T_c$.

**Pros:** Rejects strong interference in reference region.

**Cons:** Requires knowledge of nominal noise level; adaptive but less automatic.

#### **4. Smallest of (SO-CFAR) / Largest of (LO-CFAR)**
**SO-CFAR:**
$$\eta = \alpha \cdot \min(\bar{x}_{\text{left}}, \bar{x}_{\text{right}})$$

(Use smaller average from left/right reference windows)

**Advantage:** Less affected by range-varying clutter; detects trailing edges of clutter notches.

**LO-CFAR:**
$$\eta = \alpha \cdot \max(\bar{x}_{\text{left}}, \bar{x}_{\text{right}})$$

More conservative (fewer false alarms but fewer detections).

### CFAR in 2D (Range-Doppler Map)

**Problem:** Range-Doppler map has **clutter ridge at Doppler = 0** and **noise floor elsewhere**.

**2D CFAR Strategy:**

1. **For each test cell** $(r_i, f_j)$:
   - Collect reference cells in a **2D window** (rectangular or other shape)
   - Exclude test cell and guard region
   - Estimate local clutter/noise power

2. **Adaptive threshold:**
$$\eta(i, j) = \alpha \cdot \frac{1}{N_{\text{ref}}} \sum_{(i',j') \in \text{ref}} \text{Map}(i', j')$$

3. **Decision:**
$$\text{Detect if } \text{Map}(i, j) > \eta(i, j)$$

**Benefit:** Single threshold across **entire map**, automatically adapting to **range-dependent clutter and receiver gain variations**.

### Performance Metrics

**1. False Alarm Rate (FAR)**
Number of false alarms per unit time (or per cell processed):
$$P_{fa} = \frac{\text{Number of false alarms}}{\text{Total cells processed}}$$

**Desired:** $P_{fa} = 10^{-6}$ to $10^{-8}$ for practical radars.

**2. Detection Probability ($P_d$)**
Probability of detecting an actual target:
$$P_d = \frac{\text{Detections}}{{\text{Number of targets present}}}$$

**Desired:** $P_d > 0.9$ (90%).

**3. ROC Curve (Receiver Operating Characteristic)**
Plot $P_d$ vs $P_{fa}$ for various threshold settings.

**Characteristic:**
- **Higher $P_{fa}$** → **Higher $P_d$** (lower threshold)
- **Lower $P_{fa}$** → **Lower $P_d$** (higher threshold)
- **Goal:** Maximize $P_d$ while maintaining acceptable $P_{fa}$

**CFAR maintains $P_{fa}$ constant**, so ROC curve is vertical (ideal).

### SNR Requirement (Detectability Factor)

**For Gaussian signal + Gaussian noise, probability of detection:**
$$P_d = Q\left(\sqrt{2(1+\text{SNR}^{-1})} Q^{-1}(P_{fa})\right)$$

where $Q$ is the **complementary error function**.

**Practical interpretation:**
- At $P_{fa} = 10^{-6}$, $Q^{-1}(10^{-6}) \approx 4.75$
- For $P_d = 0.9$: Need **SNR ≈ 12-15 dB** (depending on pulse integration)

**With coherent integration of $L$ pulses:** SNR improves by factor $L$, so requirement drops by $10 \log_{10}(L)$ dB.

### Issues and Limitations

**1. Target Masking**
If **multiple targets exist** close together (range or Doppler):
- Strong target causes high threshold in its vicinity
- Weak target may be **masked** (FN: False Negative)

**Mitigation:** Use **multi-target detection algorithms** or hierarchical thresholding.

**2. Clutter Edges (Notch Effect)**
At **edges of clutter**, reference cells mix clutter and noise:
- Threshold becomes **unpredictable**
- Can create **ghost detections** (false positives)

**Mitigation:** Use **SO-CFAR or OS-CFAR** at clutter boundaries.

**3. Non-Gaussian Clutter**
Sea clutter, weather, etc., often have **heavy tails** (more extreme values than Gaussian).

**Effect:** Standard CFAR over-estimates threshold, misses targets.

**Mitigation:** Use **Weibull or K-distribution models**; switch to **OS-CFAR**.

**4. Doppler Walk (Moving Targets with Acceleration)**
Accelerating targets may **spread across multiple Doppler bins**.

**Effect:** Reduced SNR per bin; CFAR threshold may reject weak accelerating targets.

**Mitigation:** Pre-compensate for acceleration (matched filter) before CFAR.

### Practical Radar CFAR Algorithm

**Pseudocode for CA-CFAR on range-Doppler map:**

```python
Map = range_doppler_map  # NR × ND matrix (NR range bins, ND Doppler bins)
N_ref = 8  # Reference cells on each side
M_guard = 2  # Guard cells
alpha = 5.7  # Threshold scaling (P_fa = 10^-6, 16 ref cells)

detections = []

for r in range(M_guard + 1, NR - M_guard - 1):
    for d in range(N_ref + M_guard, ND - N_ref - M_guard):
        # Collect reference cells (avoid center and guard)
        ref_cells = []
        for dr in range(-N_ref - M_guard, N_ref + M_guard + 1):
            if abs(dr) > M_guard:  # Skip guard region
                ref_cells.append(Map[r + dr, d])
        
        # Estimate threshold
        ref_power = np.mean(np.abs(ref_cells)**2)
        threshold = alpha * ref_power
        
        # Test
        test_power = np.abs(Map[r, d])**2
        if test_power > threshold:
            detections.append((r, d, test_power))

return detections
```

### Connection to Other Sections

- **Range-Doppler Map:** CFAR operates on this 2D representation
- **Clutter Cancellation:** Pre-processing step; CFAR then operates on residual clutter
- **Matched Filtering:** Output fed to CFAR
- **Signal Detection:** CFAR is the final decision stage before target reporting

<!-- radar_algo.ipynb, markdown cell 16 -->
## 10. TIME DIFFERENCE OF ARRIVAL (TDoA) LOCALIZATION - THEORY

### Localization Problem: From Detection to Location

**Range-Doppler provides:**
- Target **range** (distance from radar)
- Target **Doppler** (radial velocity)

**Missing:** Target **angle** (direction) in 2D/3D space.

**TDoA solution:** Use **multiple receivers** at known locations. Time difference of signal arrival between receivers determines target location via **hyperbolic geometry**.

### Geometric Basis: Hyperbolic Curves

**Setup:**
- Two receivers (RX1, RX2) at known positions $\mathbf{r}_1, \mathbf{r}_2$
- Target (unknown position) $\mathbf{r}_t$
- Signal arrives at RX1 at time $t_1$, at RX2 at time $t_2$

**Time difference of arrival (TDoA):**
$$\Delta t = t_2 - t_1 = \frac{|\mathbf{r}_t - \mathbf{r}_2|}{c} - \frac{|\mathbf{r}_t - \mathbf{r}_1|}{c}$$

where $c$ is speed of light.

**Simplified:**
$$c \cdot \Delta t = d_2 - d_1$$

where $d_i = |\mathbf{r}_t - \mathbf{r}_i|$ is distance from target to RX$i$.

**Geometric interpretation:** The **locus of points** where $d_2 - d_1 = \text{constant}$ forms a **hyperbola** with foci at RX1 and RX2.

**Why hyperbola?** By definition: hyperbola is set of points where **difference of distances to two foci is constant**.

### Mathematical Description of Hyperbola

**Standard form (2D, foci on x-axis):**

$$\frac{x^2}{a^2} - \frac{y^2}{b^2} = 1$$

where:
- $a = \frac{c \Delta t}{2}$ (semi-major axis)
- $c_{\text{hyperbola}} = \frac{D}{2}$ (distance from center to focus, $D$ is distance between receivers)
- $b = \sqrt{c_{\text{hyperbola}}^2 - a^2}$ (semi-minor axis)

**Example:**
- RX1 at $(-100, 0)$, RX2 at $(+100, 0)$, so $D = 200$ m
- $\Delta t = 100$ ns
- $a = \frac{3 \times 10^8 \times 100 \times 10^{-9}}{2} = 15$ m
- $c_{\text{hyperbola}} = 100$ m
- $b = \sqrt{100^2 - 15^2} = \sqrt{9775} \approx 98.9$ m

**Target lies somewhere on this hyperbola**, but **exact location is ambiguous** (two branches).

### Multi-Receiver Localization (3+ Receivers)

**With 2 receivers:** Hyperbola (infinite points along curve).

**With 3 receivers (RX1, RX2, RX3):**
- Pair (RX1, RX2): Hyperbola 1
- Pair (RX1, RX3): Hyperbola 2
- **Intersection:** Two hyperbolas intersect at **1-2 points** (target location ± ambiguity).

**With 4 receivers:** Intersection becomes **unique point** (full 2D localization).

**General rule:** $N$ receivers in **2D space** → Can localize in **N-1 dimensions**.

### Measurement Model

**Received signal at receiver $i$:**
$$r_i(t) = A(t) \cdot \delta(t - t_i) + n_i(t)$$

where:
- $t_i = d_i / c + t_0$ (propagation time + unknown transmit time $t_0$)
- $A(t)$ amplitude (known from transmitted signal)
- $n_i(t)$ noise

**TDoA measurement (via cross-correlation or matched filtering):**
$$\hat{\Delta t}_{ij} = \hat{t}_i - \hat{t}_j = \frac{d_i - d_j}{c}$$

**Error model:**
$$\hat{\Delta t}_{ij} = \Delta t_{ij}^{\text{true}} + \epsilon_{ij}$$

where $\epsilon_{ij}$ is measurement noise (typically Gaussian, $\sigma_{\epsilon} \sim 1-10$ ns for good systems).

### Chan's Algorithm for TDoA-Based Localization

**Goal:** Estimate target position $\mathbf{r}_t = [x, y]^T$ from $N$ receivers.

**Classical method:** Linearize hyperbolic equations and solve via least squares.

**Chan's method (1983):** **Two-step weighted least squares**, more numerically stable.

#### **Step 1: Range Difference Equations**

From receiver 1 as reference, define:
$$\psi_i = c \Delta t_{i1} = d_i - d_1 \quad i = 2, 3, \ldots, N$$

**Hyperbolic constraint:**
$$(x - x_i)^2 + (y - y_i)^2 - [(x - x_1)^2 + (y - y_1)^2 - \psi_i^2] = 0$$

**Expand and linearize** (subtract adjacent equations):
$$\mathbf{H} \mathbf{p} = \mathbf{b}$$

where:
- $\mathbf{p} = [x, y, r_1^2]^T$ (unknowns: target position + $r_1^2$ as auxiliary variable)
- $\mathbf{H}$ is the **Jacobian** matrix (geometry-dependent)
- $\mathbf{b}$ contains measured $\psi_i$ values

**Linear system (for $N \geq 3$ receivers):**
$$\mathbf{H} = 2 \begin{bmatrix} x_2 - x_1 & y_2 - y_1 & -\psi_2 \\ x_3 - x_1 & y_3 - y_1 & -\psi_3 \\ \vdots & \vdots & \vdots \end{bmatrix}$$

**Least squares solution (step 1):**
$$\hat{\mathbf{p}}_1 = (\mathbf{H}^T \mathbf{H})^{-1} \mathbf{H}^T \mathbf{b}$$

#### **Step 2: Weighted Least Squares**

**Problem:** Step 1 introduces bias due to measurement errors in $\psi_i$.

**Weighting:** Upweight measurements with **smaller errors**.

**Weight matrix:**
$$\mathbf{W} = \text{diag}(w_2, w_3, \ldots, w_N)$$

where $w_i \propto 1 / \sigma_i^2$ (inverse of measurement noise variance).

**Weighted solution (step 2):**
$$\hat{\mathbf{p}}_2 = (\mathbf{H}^T \mathbf{W} \mathbf{H})^{-1} \mathbf{H}^T \mathbf{W} \mathbf{b}$$

**Extract position:**
$$\hat{\mathbf{r}}_t = [\hat{x}, \hat{y}]^T = \hat{\mathbf{p}}_2(1:2)$$

### Accuracy Analysis

**Cramer-Rao Lower Bound (CRLB):**

The **minimum achievable localization error** (lower bound):

**For 4 receivers in 2D:**
$$\sigma_{\text{position}}^2 \geq \frac{1}{\mathbf{F}} \quad \text{(per dimension)}$$

where $\mathbf{F}$ is the **Fisher Information Matrix**.

**For TDoA system:**
$$\text{CRLB} \propto \frac{c \sigma_{\Delta t}}{|\sin(\theta_{\text{geom}})|} \cdot \frac{1}{N}$$

where:
- $\sigma_{\Delta t}$: Time difference measurement error (ns)
- $\theta_{\text{geom}}$: Geometric dilution (angle between TDoA hyperbola and target position)
- $N$: Number of receiver pairs

**Physical interpretation:**
- **Better time resolution** → **Better localization** (inverse proportional to $\sigma_{\Delta t}$)
- **Geometry matters:** Receivers positioned to maximize angle between hyperbolas
- **More receivers** → Lower error (due to $\sqrt{N}$ averaging)

### Practical Considerations

**1. Synchronization**

**Challenge:** Multiple receivers must have **synchronized clocks**.

**Error:** Clock offset $\delta t$ directly translates to **position error**.

Example: $\delta t = 1$ ns → Position error ≈ 30 cm (unacceptable for some applications).

**Solution:** GPS-synchronized receivers, disciplined oscillators, or **clock offset estimation**.

**Clock offset in system:**
$$\hat{\Delta t}_{ij} = \Delta t_{ij}^{\text{true}} + (\delta t_i - \delta t_j)$$

**Estimation:** Use **known target location** (calibration) to estimate and subtract clock errors.

**2. Multipath**

**Problem:** Signal reflects off buildings/terrain before reaching receiver.

**Effect:** Apparent delay is **longer** than direct path:
$$\hat{\Delta t}_{\text{measured}} > \Delta t_{\text{true}}$$

**Result:** Localization error (can be several meters for strong multipath).

**Mitigation:**
- Use **time-resolved correlators** (early/late gates) to detect multipath
- **Reject measurements** with detected multipath
- Use **spatial diversity** (multiple antennas per receiver) to null multipath

**3. Receiver Geometry (GDOP)**

**Geometric Dilution of Precision (GDOP):**

Measures how **receiver geometry affects localization accuracy**.

**GDOP = $\sqrt{\text{trace}((\mathbf{H}^T \mathbf{H})^{-1})}$**

**Interpretation:**
- **GDOP = 1:** Excellent geometry (independent measurements)
- **GDOP = 10:** Poor geometry (receivers aligned; redundant measurements)

**Rule of thumb:** Try to position receivers such that **receiver-target angles are well-distributed** (not collinear).

### TDoA vs. DoA (Direction of Arrival)

**DoA (Beamforming/Array approach):**
- Uses **single receiver with antenna array**
- Measures **phase difference across array elements**
- Resolution: $\Delta \theta \propto \lambda / L$ (wavelength / array length)
- **Advantage:** Single device; real-time
- **Disadvantage:** Limited by physical array size

**TDoA (Multi-receiver approach):**
- Uses **multiple distributed receivers**
- Measures **time differences between receivers**
- Resolution: $\Delta r \propto c \sigma_{\Delta t}$ (speed of light × time resolution)
- **Advantage:** Can achieve high accuracy with inexpensive receivers
- **Disadvantage:** Requires synchronized receivers; larger spatial footprint

### 3D Localization (Range + TDoA)

**Dimension upgrade:**

**Single radar + TDoA:**
- Radar provides **range** ($d_1$ from radar position)
- TDoA provides **range difference** ($d_i - d_1$ from other receivers)
- Combined: **3D localization** (2D from TDoA + 1D from radar range)

**Equations:**
1. From radar: $d_{\text{radar}} = r_{\text{known}}$
2. From TDoA pairs: $d_i - d_1 = c \Delta t_{i1}$

**Solve:** Overdetermined system (more equations than unknowns) → Use least squares.

### Connection to Other Sections

- **Range-Doppler Map:** Radar provides **range** measurement
- **Doppler/Velocity:** Can estimate **radial velocity** from Doppler, useful for tracking
- **Direction Finding (DoA):** Alternative to TDoA using phased arrays
- **Fusion:** Combine radar range + TDoA + velocity for **comprehensive 3D tracking**

### Summary of TDoA Localization Steps

1. **Measure TDoA** between receiver pairs (correlation-based time delay estimation)
2. **Form hyperbolic equations** from range differences
3. **Solve Chan's algorithm** (or other methods) for target position
4. **Error correction:** Account for clock offsets, multipath, noise
5. **Output:** $(x, y)$ or $(x, y, z)$ position estimate with uncertainty bounds

<!-- radar_algo.ipynb, markdown cell 18 -->
### Chan's Algorithm (Closed-Form Estimation)
Chan's algorithm provides a non-iterative, closed-form solution for TDoA localization. It linearizes the problem and solves it using least squares.

<!-- radar_algo.ipynb, markdown cell 20 -->
## 11. ADAPTIVE BEAMFORMING & RF SIGNAL PROCESSING - THEORY

### Motivation: Beamforming in Hostile Environments

**Static beamforming (from earlier sections):**
- Steers array to receive from **target direction** $\theta_0$
- Uses steering vector: $\mathbf{w} = \mathbf{a}(\theta_0)$

**Limitation:** In presence of **strong interference or clutter**, static beam is ineffective.

**Adaptive beamforming:**
- **Learns** from received data which directions contain targets vs. interference
- **Adjusts weights** to **amplify target direction** and **null interference directions**
- **Result:** Maximum SINR (Signal-to-Interference-plus-Noise Ratio)

### Array Signal Model (Multi-Source)

**Received signal at $M$-element array:**
$$\mathbf{x}(t) = \sum_{k=1}^{K} s_k(t) \mathbf{a}(\theta_k) + \sum_{j=1}^{J} i_j(t) \mathbf{a}(\theta_{i,j}) + \mathbf{n}(t)$$

where:
- $s_k(t)$: $k$-th desired signal (target)
- $i_j(t)$: $j$-th interference (jamming, clutter)
- $\mathbf{a}(\theta_k)$: Steering vector to target at angle $\theta_k$
- $\mathbf{a}(\theta_{i,j})$: Steering vector to interference at angle $\theta_{i,j}$
- $\mathbf{n}(t)$: Thermal noise

**Snapshot covariance matrix:**
$$\mathbf{R} = \mathbb{E}[\mathbf{x}(t) \mathbf{x}^H(t)]$$

**Decomposition:**
$$\mathbf{R} = \mathbf{R}_{\text{signal}} + \mathbf{R}_{\text{interference}} + \mathbf{R}_{\text{noise}}$$

### The Wiener Filter (Optimal Adaptive Filter)

**Goal:** Design weight vector $\mathbf{w}$ to **maximize SINR**:

$$\text{SINR} = \frac{E[|y_{\text{signal}}|^2]}{E[|y_{\text{interference}} + y_{\text{noise}}|^2]} = \frac{\mathbf{w}^H \mathbf{R}_{\text{signal}} \mathbf{w}}{\mathbf{w}^H (\mathbf{R}_{\text{interference}} + \mathbf{R}_{\text{noise}}) \mathbf{w}}$$

**Constraint:** Preserve target signal (distortionless constraint):
$$\mathbf{w}^H \mathbf{a}(\theta_0) = 1$$

**Optimal solution (Wiener-Hopf solution):**

$$\mathbf{w}_{\text{opt}} = \frac{(\mathbf{R}_{\text{interference}} + \mathbf{R}_{\text{noise}})^{-1} \mathbf{a}(\theta_0)}{\mathbf{a}^H(\theta_0) (\mathbf{R}_{\text{interference}} + \mathbf{R}_{\text{noise}})^{-1} \mathbf{a}(\theta_0)}$$

**Simplified form** (using total covariance $\mathbf{R}$):

$$\mathbf{w}_{\text{opt}} = \frac{\mathbf{R}^{-1} \mathbf{a}(\theta_0)}{\mathbf{a}^H(\theta_0) \mathbf{R}^{-1} \mathbf{a}(\theta_0)}$$

**Interpretation:**
- $\mathbf{R}^{-1}$: Whitens the data (removes correlations)
- $\mathbf{a}(\theta_0)$ in numerator: Steers to target direction
- Denominator: Normalizes for unity gain to target

### Minimum Variance Distortionless Response (MVDR) / Capon's Method

**Alternative formulation** for adaptive beamforming:

**Problem:**
$$\min_{\mathbf{w}} \mathbf{w}^H \mathbf{R} \mathbf{w} \quad \text{subject to} \quad \mathbf{w}^H \mathbf{a}(\theta_0) = 1$$

(Minimize output power while preserving target)

**Lagrangian solution:**
$$\mathbf{w}_{\text{MVDR}} = \frac{\mathbf{R}^{-1} \mathbf{a}(\theta_0)}{\mathbf{a}^H(\theta_0) \mathbf{R}^{-1} \mathbf{a}(\theta_0)}$$

**Same as Wiener filter!** (Under white noise assumption, optimal is minimum variance.)

**Interpretation:**
- Finds weights that **minimize total output power**
- While **steering unit gain toward target**
- **Nulls interference** (which contains most power) naturally

### Beamformer Output and Beam Pattern

**Output signal:**
$$y = \mathbf{w}^H \mathbf{x}$$

**Beam response to angle $\theta$:**
$$B(\theta) = \mathbf{w}^H \mathbf{a}(\theta)$$

**Ideal beam pattern:**
- **Mainlobe:** Unit response at $\theta = \theta_0$ ($B(\theta_0) = 1$)
- **Sidelobes:** Attenuated response at other angles
- **Nulls:** Zero response at interference directions

### Adaptive Processing Steps

**Procedure for real-time adaptive beamforming:**

**1. Data Collection**
Collect $N$ snapshots: $\{\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_N\}$

**2. Covariance Estimation**
$$\hat{\mathbf{R}} = \frac{1}{N} \sum_{n=1}^{N} \mathbf{x}_n \mathbf{x}_n^H$$

**3. Matrix Inversion**
$$\hat{\mathbf{R}}^{-1}$$

**4. Weight Computation**
$$\hat{\mathbf{w}} = \frac{\hat{\mathbf{R}}^{-1} \mathbf{a}(\theta_0)}{\mathbf{a}^H(\theta_0) \hat{\mathbf{R}}^{-1} \mathbf{a}(\theta_0)}$$

**5. Beamformer Output**
$$y_n = \hat{\mathbf{w}}^H \mathbf{x}_n$$

**Complexity:** $\mathcal{O}(M^3)$ per update (matrix inversion).

### LMS-Based Adaptive Filtering

**Problem with Wiener:** Requires knowing or estimating $\mathbf{R}$ (expensive for high $M$).

**Alternative: Least Mean Squares (LMS)**

**Principle:** Iteratively **minimize error** between desired output and actual output.

**Setup:**
- **Reference signal (training):** $d_n$ (e.g., known target template or previous decision)
- **Array input:** $\mathbf{x}_n$
- **Error:** $e_n = d_n - \mathbf{w}^H \mathbf{x}_n$

**LMS update rule:**
$$\mathbf{w}_{n+1} = \mathbf{w}_n + \mu \cdot e_n \cdot \mathbf{x}_n$$

where $\mu$ is **step size** (learning rate).

**Advantages:**
- **No matrix inversion** (low complexity: $\mathcal{O}(M)$ per update)
- **Converges to Wiener solution** (over many iterations)
- **Adaptive to time-varying signals**

**Disadvantages:**
- **Slower convergence** than direct Wiener
- **Requires reference signal** (training data)
- **Step size tuning** critical (too large → instability; too small → slow convergence)

**Convergence condition:**
$$0 < \mu < \frac{2}{\lambda_{\max}(\mathbf{R})}$$

where $\lambda_{\max}$ is largest eigenvalue of covariance matrix.

### Recursive Least Squares (RLS)

**Improvement over LMS: Faster convergence**

**Principle:** Keep **running inverse** of covariance matrix updated incrementally.

**RLS update:**
$$\mathbf{P}_n = \mathbf{P}_{n-1} - \frac{\mathbf{P}_{n-1} \mathbf{x}_n \mathbf{x}_n^H \mathbf{P}_{n-1}}{1 + \mathbf{x}_n^H \mathbf{P}_{n-1} \mathbf{x}_n}$$

$$\mathbf{w}_n = \mathbf{w}_{n-1} + \mathbf{P}_n \mathbf{x}_n (d_n - \mathbf{w}_{n-1}^H \mathbf{x}_n)$$

**Advantages:**
- **Exponential convergence** (much faster than LMS)
- **Optimal in sense of LS** (exact solution at each step)

**Disadvantages:**
- **Higher complexity:** $\mathcal{O}(M^2)$ per update
- **Numerical stability issues** (matrix inversion in iterations)

**Forgetting factor** (for time-varying signals):
$$\mathbf{P}_n = \frac{1}{\lambda} \left[ \mathbf{P}_{n-1} - \frac{\mathbf{P}_{n-1} \mathbf{x}_n \mathbf{x}_n^H \mathbf{P}_{n-1}}{\lambda + \mathbf{x}_n^H \mathbf{P}_{n-1} \mathbf{x}_n} \right]$$

where $0 < \lambda \leq 1$ downweights old data (e.g., $\lambda = 0.99$).

### Practical Beamformer Design

**Key parameters:**

1. **Number of antennas ($M$):** More antennas → better interference rejection (more DOF)
2. **Antenna spacing ($d$):** Typically $d = \lambda/2$ to avoid aliasing
3. **Frequency:** Higher frequency → smaller wavelength → more compact array
4. **Sample duration ($N$):** More snapshots → better covariance estimate; also slower updates

**Trade-offs:**

| Parameter | Advantage | Disadvantage |
|-----------|-----------|--------------|
| **Large $M$** | Better nulling | Higher cost, more channels |
| **Small $d$** | No aliasing | Weaker directivity per element |
| **High $f$** | Compact | More mm-wave challenges |
| **Large $N$** | Better estimate | Slower tracking of motion |

### Beamformer Performance Metrics

**1. Directivity:** How much power is concentrated in mainlobe
$$D = \frac{P_{\text{mainlobe}}}{P_{\text{total}}}$$

**2. Gain in target direction**
$$G(\theta_0) = |B(\theta_0)|^2 \approx M \text{ (for omni-directional elements)}$$

**3. Null depth:** How much interference is rejected
$$\text{Null depth} = 1 / |B(\theta_{\text{interference}})|^2$$

Typically **30-60 dB** for adaptive beamformers.

**4. Sensitivity to steering errors**
$$\text{Gain loss} = |B(\theta_0 + \Delta\theta)|^2 / |B(\theta_0)|^2$$

Adaptive beamformers are **more robust** to angle errors than static beams.

### Connection to Other Sections

- **Array Manifold:** Steering vector defines target direction
- **STAP:** Adds temporal (Doppler) dimension to spatial beamforming
- **Clutter Cancellation:** Adaptive weights learn to null clutter
- **LMS Algorithm:** Core adaptive algorithm for many beamformers
- **RF Chain:** Physical array + amplifiers + ADCs implement beamformer

### Practical Constraints & Limitations

**1. Finite snapshots**
With only $N$ snapshots, covariance estimate is **noisy**; this limits NULL depth.

**Minimum $N$:** Roughly $N \geq 2M$ for acceptable performance.

**2. Mutual coupling**
Antennas interact electromagnetically; actual manifold deviates from ideal.

**Compensation:** Calibration matrices or blind adaptation.

**3. Gain compression (saturation)**
Strong signals can saturate ADCs; AGC must be carefully designed.

**4. Phase noise**
RF oscillators have phase noise; degrades coherence.

**Mitigation:** Low-phase-noise oscillators, phase-locked loops.

**5. Computational load**
Real-time processing for $M$-channel, $N$-snapshot covariance inversion requires **fast DSP/FPGA**.

Typical: $M = 4-16$ antennas, $N = 64-256$ snapshots, updates every 1-10 ms.

<!-- radar_algo.ipynb, markdown cell 21 -->
## 12. ALGORITHM COMPARISON & SELECTION GUIDE

### Classification Framework

**Radar algorithms can be organized by function:**

| **Category** | **Algorithm** | **Input** | **Output** | **Purpose** |
|---|---|---|---|---|
| **Fundamentals** | I/Q Conversion | RF signal | Complex baseband | Convert RF to manageable baseband |
| | Array Manifold | Angle, frequency | Phase relationship | Describe spatial/temporal steering |
| | IQ Imbalance Correction | Impaired I/Q | Corrected I/Q | Restore signal quality |
| **Detection** | Range Compression | Pulse train | Compressed pulses | Improve range resolution |
| | Doppler Filter | Pulse train | Doppler bins | Separate targets from clutter |
| | STAP | Array + pulses | Filtered signal | Joint space-time clutter rejection |
| | Range-Doppler Map | Compressed + Doppler | 2D image | Visualize range-velocity targets |
| | CFAR | R-D map | Adaptive threshold | Detect targets at constant FAR |
| **Localization** | TDoA | Multi-receiver | Position (x,y,z) | Triangulate target location |
| | DoA/Beamforming | Array snapshot | Direction, angle | Find target direction |
| **Adaptation** | LMS/RLS | Error signal | Updated weights | Adapt to interference/motion |

### Decision Tree for Algorithm Selection

```
START: Target Detection & Localization Task
│
├─ Do you have MULTIPLE RECEIVERS or ANTENNA ARRAY?
│  │
│  ├─ YES (Multi-receiver):
│  │  └─ Want 2D/3D position?
│  │     ├─ YES → Use TDoA + Chan's algorithm
│  │     └─ NO → Use only range + Doppler
│  │
│  └─ NO (Single receiver):
│     └─ Want direction of target?
│        ├─ YES → Use Beamforming / DoA
│        └─ NO → Use only range-Doppler map
│
├─ Is CLUTTER a problem (strong reflections)?
│  │
│  ├─ YES:
│  │  └─ Do you have PULSE TRAIN (coherent)?
│  │     ├─ YES → Use STAP (best performance) or Doppler filtering (simpler)
│  │     └─ NO → Use spatial nulling or adaptive beamforming
│  │
│  └─ NO → Skip clutter cancellation
│
├─ Is MOTION of target or platform significant?
│  │
│  ├─ YES:
│  │  └─ Do you have long coherent processing interval (CPI)?
│  │     ├─ YES → Compensate range migration before Doppler processing
│  │     └─ NO → Accept SNR loss or use non-coherent integration
│  │
│  └─ NO → Standard processing
│
├─ Apply CFAR detection with parameters:
│  └─ Set P_FA based on acceptable false alarm rate
│     ├─ Severe clutter edges? → Use OS-CFAR or SO-CFAR
│     └─ Homogeneous clutter? → Use CA-CFAR
│
END: Output target list [(range, Doppler, power, position), ...]
```

### Algorithm Complexity Comparison

| **Algorithm** | **Time Complexity** | **Space** | **Latency** | **Real-Time Feasible?** |
|---|---|---|---|---|
| **Doppler Filter (FFT)** | $\mathcal{O}(L \log L)$ | $\mathcal{O}(L)$ | ~1 ms | ✓ Yes |
| **Range Compression** | $\mathcal{O}(N \log N)$ | $\mathcal{O}(N)$ | ~1 ms | ✓ Yes |
| **Range-Doppler Map (2D FFT)** | $\mathcal{O}(NL \log(NL))$ | $\mathcal{O}(NL)$ | ~10 ms | ✓ Yes |
| **CFAR (per map)** | $\mathcal{O}(NL)$ | $\mathcal{O}(1)$ | ~5 ms | ✓ Yes |
| **LMS Beamforming** | $\mathcal{O}(M)$ per sample | $\mathcal{O}(M)$ | ~100 µs | ✓ Yes |
| **MVDR Beamforming** | $\mathcal{O}(M^3)$ per update | $\mathcal{O}(M^2)$ | ~10 ms | ✓ Yes (if M ≤ 16) |
| **STAP (Full-dimensional)** | $\mathcal{O}((ML)^3)$ | $\mathcal{O}((ML)^2)$ | ~1 s | ✗ No (unless reduced-dim) |
| **STAP (Kronecker factored)** | $\mathcal{O}(M^3 + L^3)$ | $\mathcal{O}(M^2 + L^2)$ | ~100 ms | ✓ Yes (with GPU) |
| **Chan's TDoA Algorithm** | $\mathcal{O}(N^2)$ ($N$ = receivers) | $\mathcal{O}(N)$ | ~10 ms | ✓ Yes |

### SNR Requirements for Detection

**Assuming single pulse, Gaussian noise, desired P_d = 0.9, P_fa = 10^-6:**

| **Scenario** | **Required SNR** | **Gain from L Pulses** |
|---|---|---|
| **No clutter, no interference** | 12 dB | -10 log₁₀(L) dB loss |
| **With Doppler filtering (L pulses)** | 12 - 10 log₁₀(L) dB | Full coherent gain |
| **With range-Doppler (M×L cells)** | Similar | $(ML)$ DOF for detection |
| **With adaptive beamforming (M elements)** | 12 - 10 log₁₀(M/2) dB | ~5M dB gain possible |
| **With STAP (M×L)** | Lowest | Up to 10 log₁₀(ML) improvement |

**Practical:** 
- **Target SNR 5-10 dB:** Reliably detected with standard processing
- **Target SNR 0-5 dB:** Needs coherent integration or adaptive processing
- **Target SNR < 0 dB:** Typically missed (below noise floor)

### Precision/Resolution Trade-offs

| **Measurement** | **Resolution** | **Limited By** | **Improvement Method** |
|---|---|---|---|
| **Range** | $c/(2B)$ | Bandwidth $B$ | Wider TX bandwidth, chirp signals |
| **Doppler** | $1/(LT_p)$ | CPI length | Longer coherent dwell, more pulses |
| **Angle (Beamforming)** | $\lambda/(2L_a)$ | Array length | More antennas, higher frequency |
| **Angle (TDoA)** | Geometry-dependent | Receiver separation | More receivers, better geometry |
| **Velocity** | $\lambda/(2T_p)$ | Pulse interval | Shorter PRI, higher PRF |

### Complementary Strengths

**Radar + TDoA (Fusion):**
- Radar: Precise **range** and **Doppler (radial velocity)**
- TDoA: Precise **2D/3D position** (from multiple receivers)
- **Combined:** Full 3D position + velocity

**Beamforming + STAP:**
- Beamforming: Good for **single target or dominant interference**
- STAP: Better for **multiple targets + clutter** (joint optimization)
- **Trade-off:** STAP more powerful but higher complexity

**Classical Doppler + Adaptive Techniques:**
- Doppler filtering: Simple, **real-time capable**, assumes homogeneous clutter
- Adaptive (LMS/RLS): Handles **time-varying, non-homogeneous clutter**, but more complex
- **Hybrid:** Pre-process with Doppler, then adaptive refinement

### Failure Modes & Mitigations

| **Failure Mode** | **Cause** | **Impact** | **Mitigation** |
|---|---|---|---|
| **Target masking** | Strong clutter/interference nearby in R-D | Weak target missed | STAP, higher-order nulling, multiple passes |
| **Ghost detections** | Clutter edge, sidelobe leakage, multipath | False alarms | Better CFAR, SOI-CFAR, multipath rejection |
| **Range walk (motion)** | High relative acceleration, long CPI | SNR loss, target spread | Range migration compensation, shorter CPI |
| **Clock sync (TDoA)** | Unsynchronized receivers | Position error | GPS, calibration, loose coupling |
| **Null fill (beamforming)** | Insufficient training data | Degraded suppression | More snapshots, RLS adaptation |
| **Multipath (TDoA)** | Signal reflections before receivers | Delayed arrival | Time-gating, spatial diversity, null at multipath |
| **Saturation (ADC)** | Strong blooming/interference | Signal clipping | Automatic gain control, antenna isolation |

### Future Extensions & Advanced Topics

**1. Machine Learning for Detection**
- Neural networks learn **optimal thresholds** from labeled data
- Adaptive to specific environments
- Research-stage for real-time radar

**2. Phased Array with Digital Beamforming**
- Form **multiple simultaneous beams** on same aperture
- Enable **multitasking** (search + track + illumination)
- Commercial systems: AESA (Active Electronically Scanned Array) radars

**3. Compressive Sensing**
- Exploit **sparsity** of targets (few active cells in R-D map)
- Reduce **number of samples** needed for reconstruction
- Sub-Nyquist sampling with recovery guarantees

**4. Cognitive Radar**
- Radar **learns** from environment and **adapts** waveforms
- Optimize **mutual information** gain per measurement
- Dynamically allocate resources to high-value targets

**5. Multi-Function RF (MFRF)**
- Single aperture for **radar + communications + EW**
- Spectrum efficiency, reduced hardware
- Challenging: Mutual interference management

<!-- radar_algo.ipynb, markdown cell 23 -->
## CONCLUSION: INTEGRATING RADAR ALGORITHMS

### The Complete Radar Signal Processing Chain

This notebook has covered the **essential algorithms** that form the backbone of modern radar systems. Here's how they integrate:

**Signal Path:**
```
1. RF RECEIVER
   ├─ Antenna receives electromagnetic waves
   ├─ Low-noise amplifier boosts signal
   └─ Mixer converts RF to intermediate frequency (IF)

2. I/Q DEMODULATION (Fundamentals)
   ├─ Quadrature mixer splits into I and Q
   ├─ Compensate for I/Q imbalance
   └─ ADC digitizes baseband signals

3. RANGE COMPRESSION (per pulse)
   └─ Matched filter against transmitted waveform
      → Range resolution: c/(2B)

4. ARRAY PROCESSING (spatial dimension)
   ├─ Gather output from M antennas
   ├─ Form array manifold vectors
   └─ Enable spatial filtering (direction finding)

5. CLUTTER CANCELLATION (when needed)
   ├─ LMS-based adaptive filtering
   ├─ Or STAP for combined space-time
   └─ Suppress clutter ~40-60 dB

6. DOPPLER PROCESSING (pulse dimension)
   ├─ Coherent summation across L pulses
   ├─ FFT creates Doppler filter bank
   ├─ Compensate range migration if needed
   └─ Achieve coherent processing gain: 10 log₁₀(L) dB

7. 2D RANGE-DOPPLER MAP
   ├─ 2D FFT across range and Doppler dimensions
   ├─ Visualize targets in (range, velocity) space
   └─ Clutter appears as line at Doppler ≈ 0

8. CFAR DETECTION
   ├─ Adaptive threshold per cell
   ├─ Maintain constant false alarm rate
   └─ Extract target coordinates + amplitude

9. MULTI-RECEIVER LOCALIZATION (if available)
   ├─ Time difference of arrival (TDoA) between receivers
   ├─ Hyperbolic geometry → position estimate
   └─ Combined with radar range → 3D localization

10. TARGET TRACKING (post-detection)
    ├─ Kalman filter or modern tracking
    ├─ Fuse radar range + Doppler + position
    └─ Output: trajectory (position, velocity, acceleration)
```

### Key Principles Revisited

**1. Coherent Processing Gain**
- Coherently sum **L** pulses → **10 log₁₀(L) dB** SNR improvement
- Assumes **phase coherence** across pulses
- Requires **motion compensation** if target range changes

**2. Resolution vs. Ambiguity**
- **Better range resolution:** Need wider bandwidth (shorter pulse or large chirp)
- **Better Doppler resolution:** Need longer coherent dwell (more pulses)
- **But:** Longer dwell → more range walk → need compensation

**3. Spatial Processing**
- Array manifold depends on **angle** and **frequency**
- **Beamforming** steers beam; **STAP** optimizes in space-time jointly
- More antennas → higher interference rejection capability

**4. Adaptive Processing**
- **LMS:** Simple, online learning, $\mathcal{O}(M)$ complexity
- **RLS:** Faster convergence, $\mathcal{O}(M^2)$ complexity
- **MVDR:** Batch optimal, $\mathcal{O}(M^3)$ complexity
- Trade-off: Convergence speed vs. computational load

**5. Clutter Rejection**
- **Root cause:** Clutter much stronger than targets (~1000:1 power ratio)
- **Solutions:** Spatial nulling (direction-specific), Doppler filtering (velocity-specific), STAP (both)
- **Realistic:** Achieve 40-70 dB rejection; residual clutter often limits detection range

### Modern Radar Architecture Considerations

**Phased Array Radars (AESA):**
- **Digital beamforming:** Form multiple simultaneous beams
- **Agile waveforms:** Adapt transmission for each target
- **Increased complexity:** Hundreds of channels, real-time processing

**Distributed Sensor Networks:**
- **Multi-static:** Receiver(s) displaced from transmitter
- **TDoA exploitation:** Enhanced angle/height resolution
- **Fusion:** Combine detections from multiple radars

**Software-Defined Radio (SDR) Radar:**
- **Waveform flexibility:** Chirp, OFDM, noise-like signals
- **Real-time adaptation:** Respond to interference, weather
- **Integration:** Single platform for communications + radar

### When to Use Each Algorithm

**Choose based on your constraints:**

| **Constraint** | **Choose** | **Rationale** |
|---|---|---|
| **Low complexity** | Doppler filtering, CA-CFAR | Real-time on embedded systems |
| **Non-homogeneous clutter** | STAP, RLS beamforming | Adaptive to local statistics |
| **High interference** | STAP, MVDR, RLS | Maximum interference rejection |
| **High accuracy position** | TDoA + Radar range fusion | Complementary capabilities |
| **Unknown target parameters** | Blind estimation, OS-CFAR | Robust to model mismatch |
| **Long coherent dwell** | Range migration compensation | Maintain SNR over extended CPI |

### Learning Resources & Implementation Path

**Foundational concepts:**
1. **I/Q Processing:** Understand complex baseband signals
2. **Array Manifold:** Grasp spatial phase relationships
3. **Matched Filtering:** Learn range compression basics
4. **FFT/Doppler:** Pulses create Doppler resolution

**Intermediate level:**
5. **Covariance Estimation:** Foundation for adaptive algorithms
6. **LMS/RLS:** Adaptive filtering fundamentals
7. **CFAR:** Statistical detection in radar context
8. **Beamforming:** Spatial degrees of freedom

**Advanced topics:**
9. **STAP:** Joint space-time optimization
10. **TDoA Geometry:** Multi-receiver localization
11. **Motion Compensation:** Range walk correction
12. **Blind/Autonomous:** Learning without training data

### Practical Tips

**For implementation:**
1. **Start simple:** Static beamforming before adaptive
2. **Test offline:** Process recorded data before real-time
3. **Validate:** Compare against known targets (calibration)
4. **Monitor:** Track SNR, clutter rejection, false alarm rate
5. **Iterate:** Tune thresholds based on environment

**For debugging:**
1. **Plot waveforms:** Visualize I/Q constellation, range compression output
2. **Check covariance:** Rank, conditioning, stability
3. **Monitor weights:** Beamformer weight trajectories during adaptation
4. **Compare algorithms:** Side-by-side evaluation on same data

**For optimization:**
1. **Reduce computation:** Use Kronecker structure, fast matrix operations
2. **Parallelize:** GPU for FFTs, multi-core for per-cell processing
3. **Quantize carefully:** Fixed-point arithmetic requires headroom
4. **Profile:** Identify bottlenecks before optimizing

### Final Thoughts

**Radar signal processing** blends:
- **Physics:** Electromagnetic propagation, Doppler, reflectivity
- **Mathematics:** Linear algebra, statistics, optimization
- **Engineering:** Real-time constraints, hardware limitations, cost

**Modern radar systems** integrate most of these algorithms, tuning parameters to specific:
- **Environment:** Land, sea, urban, weather
- **Threats:** Clutter, interference, electronic warfare
- **Targets:** Aircraft, ships, vehicles, ground objects

**Key takeaway:** Each algorithm addresses a specific challenge (range resolution, Doppler ambiguity, clutter rejection, interference suppression). Success comes from understanding **when and how** to apply them, and recognizing that **adaptive processing** (learning from data) often outperforms fixed solutions in real-world, non-ideal conditions.

---

**Next Steps:**
- Experiment with the **code examples** in this notebook
- Modify parameters to see effects on performance
- Combine algorithms (e.g., STAP → CFAR → TDoA) into processing chain
- Study **your specific radar application** (SAR, weather radar, automotive, etc.)
