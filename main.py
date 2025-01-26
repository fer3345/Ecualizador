import numpy as np
import scipy.signal as sp_signal
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from tkinter import Tk, Scale, Label, Button, filedialog, HORIZONTAL, VERTICAL, Frame
import sounddevice as sd


def read_audio(file_path):
    fs, samples = wav.read(file_path)
    if len(samples.shape) > 1:
        samples = samples.mean(axis=1)
    return fs, samples


def save_audio(output_path, frame_rate, samples):
    samples = np.clip(samples, -32768, 32767)
    samples = samples.astype(np.int16)
    wav.write(output_path, frame_rate, samples)


def decimate_signal(signal, factor):
    return signal[::factor]


def expand_signal(signal, factor):
    expanded = np.zeros(len(signal) * factor)
    expanded[::factor] = signal
    return expanded


def lowpass_filter(signal, cutoff, fs):
    nyquist = 0.5 * fs
    norm_cutoff = cutoff / nyquist
    b, a = sp_signal.butter(4, norm_cutoff, btype="low")
    return sp_signal.filtfilt(b, a, signal)


def equalize_signal(signal, fs, gains):
    bands = [(16, 60), (60, 250), (250, 2000), (2000, 4000), (4000, 6000), (6000, 16000)]
    equalized = np.zeros_like(signal, dtype=np.float64)
    for (low, high), gain in zip(bands, gains):
        sos = sp_signal.butter(4, [low / (fs / 2), high / (fs / 2)], btype='band', output='sos')
        filtered = sp_signal.sosfilt(sos, signal)
        equalized += gain * filtered
    return equalized


def plot_signals(original, processed, fs):
    time_original = np.linspace(0, len(original) / fs, num=len(original))
    time_processed = np.linspace(0, len(processed) / fs, num=len(processed))

    plt.figure(figsize=(12, 6))

    # Señal original en el dominio del tiempo
    plt.subplot(2, 2, 1)
    plt.plot(time_original, original, label="Original")
    plt.title("Señal Original - Tiempo")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")

    # Señal procesada en el dominio del tiempo
    plt.subplot(2, 2, 2)
    plt.plot(time_processed, processed, label="Procesada")
    plt.title("Señal Procesada - Tiempo")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")

    # FFT de la señal original
    freq_original = np.fft.rfftfreq(len(original), 1 / fs)
    fft_original = np.abs(np.fft.rfft(original))
    plt.subplot(2, 2, 3)
    plt.semilogx(freq_original, fft_original, label="Original")
    plt.title("Señal Original - Frecuencia")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Amplitud")

    # FFT de la señal procesada
    freq_processed = np.fft.rfftfreq(len(processed), 1 / fs)
    fft_processed = np.abs(np.fft.rfft(processed))
    plt.subplot(2, 2, 4)
    plt.semilogx(freq_processed, fft_processed, label="Procesada")
    plt.title("Señal Procesada - Frecuencia")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Amplitud")

    plt.tight_layout()
    plt.show()


def main():
    global loaded_audio, loaded_fs

    def load_audio():
        global loaded_audio, loaded_fs
        sd.stop()

        file_path = filedialog.askopenfilename(title="Seleccione un archivo de audio")
        if not file_path:
            return

        loaded_fs, loaded_audio = read_audio(file_path)

        sd.play(loaded_audio / np.max(np.abs(loaded_audio)), loaded_fs)
        Label(root, text="Audio cargado y reproduciendo...", fg="green").pack()

    def process_audio():
        Label(root, text="Generando imagenes...", fg="green").pack()
        sd.stop()
        global loaded_audio, loaded_fs

        if loaded_audio is None:
            Label(root, text="¡Por favor cargue un audio primero!", fg="red").pack()
            return

        factor = rate_scale.get()
        if factor > 1:
            processed = decimate_signal(loaded_audio, int(factor))
        elif 1 > factor > 0:
            expansion_factor = int(1 / factor)
            processed = expand_signal(loaded_audio, expansion_factor)
        elif factor == 1:  # Si el factor es 1, simplemente usamos la señal original
            processed = loaded_audio
        else:
            Label(root, text="El factor debe ser mayor que 0.", fg="red").pack()
            return

        gains = [scale.get() for scale in eq_scales]
        processed = equalize_signal(processed, loaded_fs, gains)

        plot_signals(loaded_audio, processed, loaded_fs)

        processed = processed / np.max(np.abs(processed))
        processed = processed.astype(np.float32)
        sd.play(processed, loaded_fs)

        save_audio("processed_audio.wav", loaded_fs, processed)
        Label(root, text=f"Archivo procesado y guardado como {"processed_audio.wav"}", fg="green").pack()

    root = Tk()
    root.title("Conversor y Ecualizador de Audio")

    # Factor de Conversión de Tasa de Muestreo
    Label(root, text="Factor de Conversión de Tasa de Muestreo").pack()
    rate_scale = Scale(root, from_=0.1, to=2, resolution=0.1, orient=HORIZONTAL)
    rate_scale.set(1.0)
    rate_scale.pack(pady=5)

    # Ecualizador (escalas verticales)
    eq_frame = Frame(root)
    eq_frame.pack(pady=10)
    eq_scales = []
    bands = ["Sub-Bass\n(16-60 Hz)", "Bass\n(60-250 Hz)", "Low Mids\n(250 Hz-2 kHz)",
             "High Mids\n(2-4 kHz)", "Presence\n(4-6 kHz)", "Brilliance\n(6-16 kHz)"]

    for band in bands:
        frame = Frame(eq_frame)
        frame.pack(side="left", padx=5)
        Label(frame, text=band, wraplength=100).pack()
        scale = Scale(frame, from_=10, to=-10, resolution=0.1, orient=VERTICAL)  # Invertir rango
        scale.set(0.0)  # Iniciar en la mitad del rango (0)
        scale.pack()
        eq_scales.append(scale)

    Button(root, text="Cargar Audio", command=load_audio).pack(pady=5)
    Button(root, text="Procesar Audio", command=process_audio).pack(pady=5)

    root.mainloop()


loaded_audio = None
loaded_fs = None

#Main
if __name__ == "__main__":
    main()
