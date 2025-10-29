# gen_alarm.py — creates alarm.wav in the current folder
import numpy as np, wave

sr = 44100          # sample rate (Hz)
freq = 1000         # tone frequency (Hz)
dur = 0.8           # seconds
amp = 0.6           # 0..1

t = np.arange(int(sr*dur))
samples = amp*np.sin(2*np.pi*freq*t/sr)

# quick fade in/out to avoid click
fade = int(0.02*sr)
window = np.ones_like(samples)
window[:fade] = np.linspace(0,1,fade)
window[-fade:] = np.linspace(1,0,fade)
samples *= window

# convert to 16-bit PCM and write wav
data = (samples*32767).astype(np.int16)

with wave.open("alarm.wav", "w") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)      # 16-bit
    wf.setframerate(sr)
    wf.writeframes(data.tobytes())

print("✅ Wrote alarm.wav")
