import os
os.makedirs('/scratch/vedansh/.cache', exist_ok=True)
os.environ['TRANSFORMERS_CACHE'] = '/scratch/vedansh/.cache/'

from Mistral import mistral
from musicgen import music_gen
import sys

def get_indices(s, sub):
    index = []
    pos = s.find(sub)
    while pos != -1:
        index.append(pos)
        pos = s.find(sub, pos + 1)

    return index


story = sys.argv[1]

with open(story, 'r') as file:
    story_text = file.read()


prompt = mistral(story_text)

start = get_indices(prompt, "Music Prompt")[-1] + 15

music_prompt = prompt[start:-5]
print(music_prompt)
music_gen([music_prompt])