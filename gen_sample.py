import os
os.makedirs('/scratch/vedansh/.cache', exist_ok=True)
os.environ['TRANSFORMERS_CACHE'] = '/scratch/vedansh/.cache/'

from Mistral import mistral, gen_story
from musicgen import music_gen
import sys

def get_indices(s, sub):
    index = []
    pos = s.find(sub)
    while pos != -1:
        index.append(pos)
        pos = s.find(sub, pos + 1)

    return index

def music_prompt_gen(story):
    prompt = mistral(story)
    start = get_indices(prompt, "Music prompt")[-1] + 15
    music_prompt = prompt[start:]
    ind = music_prompt.find('<')
    if music_prompt[ind-1] == '"':
        music_prompt = prompt[start:start+ind-1]
    else:
        music_prompt = prompt[start:start+ind]
    return music_prompt

def music_generate(music_prompt):
    return music_gen(music_prompt, duration = 10)

def story_generate(init_text):
    prompt = gen_story(init_text)
    start = get_indices(prompt, "Story")[-1] + 8
    story_prompt = prompt[start:]
    ind = story_prompt.find('<')
    if story_prompt[ind-1] == '"':
        story_prompt = prompt[start:start+ind-1]
    else:
        story_prompt = prompt[start:start+ind]
    return story_prompt

def change_dir_back():
    current_directory = os.getcwd()
    parent_directory = os.path.abspath(os.path.join(current_directory, os.pardir))
    os.chdir(parent_directory)

seeds = [
    "As the clock struck midnight, the old oak tree whispered secrets to the wind.",
    "The scent of lavender hung heavy in the air as she stepped into the abandoned mansion.",
    "In the heart of the city, where shadows danced with neon lights, a mystery unfolded.",
    "On a desolate stretch of beach, a message in a bottle washed ashore, bearing tales of lost love.",
    "The sound of a distant train whistle carried with it the promise of adventure on that fateful summer evening.",
    "Beneath the flickering streetlamp, a figure emerged from the darkness, clutching a tattered map.",
    "In the attic of her grandmother's house, she uncovered a dusty journal filled with cryptic drawings.",
    "The carnival had long packed up and left town, but the echoes of laughter lingered in the empty fairgrounds.",
    "Amongst the ruins of an ancient temple, a single rose bloomed defiantly against the passage of time.",
    "From the top of the hill, she watched the storm roll in, its fury mirrored in her own turbulent heart."
]

html_code = ''

os.chdir('Table')
os.makedirs('Samples', exist_ok=True)
os.chdir('Samples')

a = 2
b = 3

for i, seed in enumerate(seeds[a:b]):
    os.makedirs(f"Seed{a+i+1}", exist_ok=True)
    os.chdir(f"Seed{a+i+1}")

    with open(f"Seed{a+i+1}.txt", "w") as file:
        file.write(seed)
    file.close()


    for j in range(7, 10):
        os.makedirs(f"Story{j+1}", exist_ok=True)
        os.chdir(f"Story{j+1}")

        story = story_generate(seed)
        with open(f"Story{j+1}.txt", "w") as file:
            file.write(story)
        file.close()

        html_code += f'<tr>\n<td rowspan="30">{story}</td>\n'

        for k in range(10):
            os.makedirs(f"Music prompt{k+1}", exist_ok=True)
            os.chdir(f"Music prompt{k+1}")

            music_prompt = music_prompt_gen(story)
            music_prompts = [music_prompt]

            with open(f"Music prompt{k+1}.txt", "w") as file:
                file.write(music_prompt)
            file.close()

            if k == 0:
                html_code += f'<td rowspan="3">{music_prompt}</td>\n'
            else:
                html_code += f'<tr>\n<td rowspan="3">{music_prompt}</td>\n'


            for l in range(3):
                music_gen(music_prompts, idx=l)
                if l == 0:
                    html_code += f'<td>\n<audio controls>\n<source src="Samples/Seed{a+i+1}/Story{j+1}/Music prompt{k+1}/Track{l+1}.wav" type="audio/wav">\n</audio>\n</td>\n</tr>\n'
                else:
                    html_code += f'<tr>\n<td>\n<audio controls>\n<source src="Samples/Seed{a+i+1}/Story{j+1}/Music prompt{k+1}/Track{l+1}.wav" type="audio/wav">\n</audio>\n</td>\n</tr>\n'

            change_dir_back()
            
        change_dir_back()    
        with open(f"table_temp.html", "w") as file:
            file.write(html_code)

    change_dir_back()

change_dir_back()
with open(f"table_temp.html", "w") as file:
    file.write(html_code)