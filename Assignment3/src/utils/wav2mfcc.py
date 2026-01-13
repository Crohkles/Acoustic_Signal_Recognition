import numpy as np
from scipy.fftpack import dct
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Utility module implementing a simple MFCC extractor and plotting helpers.
# The implementation mirrors the typical MFCC pipeline:
# 1) pre-emphasis  2) framing  3) windowing  4) STFT/power spectrum
# 5) mel filter bank  6) log  7) DCT (keep first cep_order coeffs)
# 8) energy replacement of the first coefficient 9) liftering
# 10) dynamic features (delta, delta-delta) using a weighted slope window

def preEmphasis(src_speech, alpha=0.97):
    # Apply a first-order high-pass filter (pre-emphasis) to the input signal.
    # This emphasizes higher frequencies which can improve MFCC robustness.
    length = len(src_speech)
    speech = np.zeros(length)
    speech[0] = src_speech[0]
    speech[1:] = src_speech[1:] - alpha * src_speech[:-1]
    return speech

def windowing(frames, frame_size):
    # Multiply each frame by a Hamming window to reduce spectral leakage.
    k = np.arange(1, frame_size+1).reshape(-1, 1)
    hamming = 0.54 - 0.46 * np.cos(2 * np.pi * (k-1) / (frame_size-1))
    return frames * hamming.T

def computeSTFT(windowed_frames, frame_size):
    # Compute magnitude spectrum for each frame using an FFT size
    # that is the next power of two >= frame_size. We return the
    # one-sided magnitude spectrum (rfft) because input is real.
    fftN = 2
    while fftN < frame_size:
        fftN *= 2
    return np.abs(np.fft.rfft(windowed_frames, fftN))

def melFilterBank(filter_count, fftN, sample_rate):
    # Build a triangular mel filter bank. The bank maps FFT bins to mel
    # frequency bands and returns `filter_count` filters covering [0, sr/2].
    max_mel = 2595 * np.log10(1 + (sample_rate / 2) / 700)
    mel_points = np.linspace(0, max_mel, filter_count + 2)
    hz_points = (10 ** (mel_points / 2595) - 1) * 700

    # Map hz to the corresponding FFT bin indices (one-sided rfft length)
    bin_points = np.floor((fftN + 1) * hz_points / sample_rate).astype(int)

    filter_bank = np.zeros((filter_count, fftN // 2 + 1))

    # For each mel filter, form a triangular window in the FFT bin domain.
    for m in range(1, filter_count + 1):
        f_m_minus = bin_points[m-1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m+1]
        for k in range(f_m_minus, f_m):
            filter_bank[m-1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            filter_bank[m-1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    return filter_bank

def slope(input_seq, window):
    window = np.asarray(window).flatten()
    N=len(window)
    if(N%2==1):
        delta_win=(N-1)//2
        dimension,frame_count=input_seq.shape
        # Compute delta (slope) using a weighted linear regression window.
        # Input shape: (dim, frames). We pad with edge frames to handle
        # boundary conditions so result has the same length as input.
        left_pad = np.tile(input_seq[:, [0]], (1, delta_win))
        right_pad = np.tile(input_seq[:, [-1]], (1, delta_win))
        new_in_seq = np.hstack((left_pad, input_seq, right_pad))

        output_seq = np.zeros_like(input_seq)

        time_vec = np.arange(-delta_win, delta_win + 1)

        # denominator for normalizing the weighted slope vector
        denominator = np.dot(window, time_vec ** 2)
        slope_vec = (window * time_vec / denominator).reshape(-1, 1)

        for fr in range(frame_count):
            segment = new_in_seq[:, fr:fr+N]
            output_seq[:, fr] = (segment @ slope_vec).squeeze()

        return output_seq
    
def myMFCC(raw_speech, 
           sample_rate=16000, frame_size_sec=0.025,
            frame_shift_sec=0.01, 
            filter_count=26,
            cep_order=13,
            lifter=22):
    # Pipeline: compute MFCCs and return static + dynamic features.
    # Step 1: pre-emphasis to boost high-frequency energy
    emphasized_speech = preEmphasis(raw_speech)
    signal_length = len(emphasized_speech)

    # Step 2: framing — split signal into overlapping frames
    frame_size = int(round(sample_rate * frame_size_sec))
    frame_shift = int(round(sample_rate * frame_shift_sec))
    frame_count = int(np.floor((signal_length - frame_size) / frame_shift) + 1)

    frames = np.zeros((frame_count, frame_size))
    for i in range(frame_count):
        start = i * frame_shift
        end = start + frame_size
        frames[i, :] = emphasized_speech[start:end]

    # Step 3: windowing (Hamming)
    windowed_frames = windowing(frames, frame_size)

    # Step 4: STFT magnitude and power spectrum
    magnitude_spectrum = computeSTFT(windowed_frames, frame_size)
    power_spectrum = (1.0 / frame_size) * (magnitude_spectrum ** 2)

    # Step 5: mel filter bank -> mel energies
    fftN = magnitude_spectrum.shape[1] * 2 - 2
    mel_fbanks = melFilterBank(filter_count, fftN, sample_rate)
    mel_energy = np.dot(power_spectrum, mel_fbanks.T)
    # avoid log(0)
    mel_energy[mel_energy == 0] = np.finfo(float).eps

    # Step 6: log compression
    log_mel_energy = np.log(mel_energy)

    # Step 7: DCT to obtain cepstral coefficients
    mfcc = dct(log_mel_energy, type=2, axis=1, norm='ortho')[:, :cep_order]

    # Step 8: optionally replace the first coefficient with log energy
    energy = np.log(np.sum(power_spectrum, axis=1) + np.finfo(float).eps)
    mfcc[:, 0] = energy

    # Step 9: liftering to emphasize higher cepstral indices
    n = np.arange(1, cep_order + 1)
    # lifter_weights = 1 + (lifter / 2) * np.sin(np.pi * n / lifter)
    # mfcc = mfcc * lifter_weights

    # Transpose so shape becomes (cep_order, frames) to match slope implementation
    mfcc = mfcc.T

    # Step 10: dynamic features (Delta and Delta-Delta)
    delta_window = np.array([1, 1, 1, 1, 1])
    delta = slope(mfcc, delta_window)
    delta_delta = slope(delta, delta_window)

    # Step 11: stack static + delta + delta-delta -> final feature matrix
    full_mfcc = np.vstack((mfcc, delta, delta_delta))

    return full_mfcc, mel_fbanks, log_mel_energy, power_spectrum

def plot_waveform(signal, sr, title="Waveform"):
    plt.figure(figsize=(10,3))
    librosa.display.waveshow(signal, sr=sr)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

def plot_spectrogram(spec, sr, title="Spectrogram", y_axis="linear"):
    plt.figure(figsize=(10,4))
    librosa.display.specshow(10*np.log10(spec.T + np.finfo(float).eps),
                             sr=sr, x_axis='time', y_axis=y_axis)
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_mel_filterbank(filterbank, sr, n_fft):
    plt.figure(figsize=(10,4))
    plt.title("Mel Filter Bank")
    for i in range(filterbank.shape[0]):
        plt.plot(np.linspace(0, sr/2, n_fft//2 + 1), filterbank[i])
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

def plot_mfcc(mfcc, sr, title="MFCC"):
    plt.figure(figsize=(10,4))
    librosa.display.specshow(mfcc, sr=sr, x_axis='time')
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.show()
    