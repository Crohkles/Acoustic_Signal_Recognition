from utils.wav2mfcc import *

def main():
    file_path = 'input.wav'

    # Load waveform with original sampling rate
    signal, sr = librosa.load(file_path, sr=None)
    plot_waveform(signal, sr, "Original Waveform")

    # Compute MFCC with our implementation (returns stacked static+delta+delta-delta)
    my_mfcc, mel_fbanks, log_mel_energy, power_spectrum = myMFCC(signal, sr)

    # Visualize mel filterbank (uses estimated n_fft from power_spectrum shape)
    plot_mel_filterbank(mel_fbanks, sr, power_spectrum.shape[1] * 2 - 2)

    # Plot raw power spectrum and mel energies for inspection
    plot_spectrogram(power_spectrum, sr, "Power Spectrum", y_axis="linear")
    plot_spectrogram(np.exp(log_mel_energy), sr, "Mel Filtered Energy", y_axis="mel")

    # Plot our MFCCs (note: my_mfcc has shape (39, frames) when using 13 cepstral coeffs)
    plot_mfcc(my_mfcc, sr, "My MFCC (with Δ and ΔΔ)")

    # Compute reference MFCCs with librosa (13 static coeffs) and their deltas
    signal_preemph = preEmphasis(signal)
    librosa_mfcc_13 = librosa.feature.mfcc(y=signal_preemph, sr=sr, n_mfcc=13, n_mels=26, hop_length=int(sr*0.01), n_fft=2048)
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_mels=26,
        hop_length=int(sr*0.01), n_fft=2048
    )
    librosa_mfcc_13[0, :] = np.log(np.sum(mel, axis=0) + np.finfo(float).eps)
    delta = librosa.feature.delta(librosa_mfcc_13, order=1)
    delta2 = librosa.feature.delta(librosa_mfcc_13, order=2)
    librosa_mfcc = np.vstack([librosa_mfcc_13, delta, delta2])

    # Plot reference MFCCs for visual comparison
    plot_mfcc(librosa_mfcc, sr, "Librosa MFCC (39 dims)")

    # Compute a simple average absolute difference on the first 13 static coefficients
    min_len = min(my_mfcc.shape[1], librosa_mfcc.shape[1])
    diff = np.mean(np.abs(my_mfcc[:13, :min_len] - librosa_mfcc[:13, :min_len]))
    print(f"average MFCC diffrence（the first 13 dimensions）: {diff:.4f}")



if __name__ == '__main__':
    main()