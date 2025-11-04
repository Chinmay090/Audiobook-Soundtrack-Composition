import torchaudio
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write
import subprocess

def music_gen(desc, duration=15, idx = 0):
    # os.system("module add u18/ffmpeg/5.0.1")
    subprocess.run("module add u18/ffmpeg/5.0.1", shell=True, capture_output=True)

    model = MusicGen.get_pretrained('melody')
    model.set_generation_params(duration=duration)

    melody = [None]*len(desc)
    sr = None

    descriptions = desc
    
    #melody, sr = torchaudio.load('./assets/bach.mp3')
    # melody[None].expand(3, -1, -1), sr
    wav = model.generate_with_chroma(descriptions, melody, sr)

    for i, one_wav in enumerate(wav):
        # Will save under {idx}.wav, with loudness normalization at -14 db LUFS.
        return audio_write(f'Track{idx+1}', one_wav.cpu(), model.sample_rate, strategy="loudness")
