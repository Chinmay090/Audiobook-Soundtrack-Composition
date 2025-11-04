import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def mistral(story):

    # THIS COMMENTED PART IS FOR INPUT FILE WHERE ALTERNATE LINES OF THE TXT FILE
    # HAS THE STORY AND THE REST HAS TIME STAMPS.


    # def read_even_lines(file_path):
    #     even_lines = []
    #     with open(file_path, 'r') as file:
    #         lines = file.readlines()
    #         even_lines = [line.strip() for i, line in enumerate(lines) if i % 2 != 0]
    #     return ' '.join(even_lines)

    # output_file = sys.argv[2]
    # story = read_even_lines(story)



    model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1", device_map = 'auto', torch_dtype = torch.float16)
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")


    # messages = [
    #     {"role": "user", "content": """
    #     You are a very good composer and I require you to describe the kind of music that could be
    #     described for a given story for which you will be highly be rewarded.

    #     Following is the story you need to make a Music Prompt for

    #     Story: "As the sun dipped below the horizon, casting hues of pink and orange across the sky, Sarah and Mark stood hand in hand on the cliff's edge, their silhouettes melding into the fading light. The distant sound of waves crashing against the rocks below added a soothing rhythm to the moment, as they gazed out at the vast expanse of the ocean spread out before them. A gentle breeze stirred Sarah's hair as Mark turned to her, a soft smile playing on his lips. In that moment, time seemed to stand still, as if the universe itself had paused to witness the beauty of their love."
    #     """
    #     },
    #     {"role": "assistant", "content": """
    #     Music prompt: "The background music should be ambient and chillout, featuring a combination of piano, strings, and subtle electronic beats. It should evoke feelings of calmness, reflection, and romance, complementing the serene atmosphere of the scene without overpowering it."
    #     """
    #     },
    #     {"role": "user", "content": """
    #     You are a very good composer and I require you to describe the kind of music that could be
    #     described for a given story for which you will be highly be rewarded.

    #     Following is the story you need to make a Music Prompt for

    #     Story: "As the rain poured down in torrents outside, Emily sat by the window with a cup of steaming tea in her hands, lost in thought. The soft glow of the lamp illuminated the cozy living room, casting a warm ambiance. Thunder rumbled in the distance, punctuating the silence with its deep resonance. Despite the storm raging outside, Emily felt a sense of peace enveloping her, as if the turmoil within her soul was being soothed by the gentle melody of the rain."
    #     """
    #     },
    #     {"role": "assistant", "content": """
    #     Music prompt: "The background music should be characterized by a blend of jazz and blues, featuring the soulful melodies of a saxophone accompanied by the deep resonance of a double bass and the soft rhythms of brushed drums. It should evoke feelings of reflection, melancholy, and coziness, enhancing the introspective mood of the scene without overshadowing it."
    #     """
    #     },
    #     {"role": "user", "content": """
    #     You are a very good composer and I require you to describe the kind of music that could be
    #     described for a given story for which you will be highly be rewarded.

    #     Following is the story you need to make a Music Prompt for

    #     Story: "As the sun began to rise over the mist-covered meadow, Lucy tiptoed through the dew-kissed grass, a sense of anticipation bubbling within her. In her hands, she held a basket filled with freshly picked wildflowers, their vibrant colors contrasting against the serene backdrop of nature awakening. Birds chirped in the trees, their cheerful melodies adding to the symphony of the morning. With each step, Lucy felt a growing excitement in her heart, knowing that today would be the start of a new adventure."
    #     """
    #     },
    #     {"role": "assistant", "content": """
    #     Music prompt: "The background music should feature a folk-inspired arrangement, incorporating the harmonious tones of an acoustic guitar, the emotive strains of a violin, and the gentle melodies of a flute. It should evoke feelings of joy, hope, and upliftment, resonating with the sense of anticipation and excitement present in the scene."
    #     """
    #     },
    #     {"role": "user", "content": """
    #     You are a very good composer and I require you to describe the kind of music that could be
    #     described for a given story for which you will be highly be rewarded.

    #     Following is the story you need to make a Music Prompt for

    #     Story: "As twilight descended upon the city, Jacob leaned against the railing of the rooftop terrace, his gaze fixed on the skyline glittering with lights. The bustling streets below seemed to slow down as the evening settled in, enveloping the urban landscape in a serene ambiance. From afar, the distant hum of traffic and the occasional laughter of passersby drifted up to where Jacob stood, creating a comforting backdrop to his solitary contemplation."
    #     """
    #     },
    #     {"role": "assistant", "content": """
    #     Music prompt: "The background music should feature ambient electronic sounds, characterized by the ethereal tones of synthesizers and atmospheric pads, accompanied by minimal percussion. It should evoke a sense of reflection, introspection, and peace, enhancing the contemplative mood of the scene as Jacob takes in the tranquil cityscape from the rooftop terrace."
    #     """
    #     },
    #     {"role": "user", "content": """
    #     You are a very good composer and I require you to describe the kind of music that could be
    #     described for a given story for which you will be highly be rewarded.

    #     Following is the story you need to make a Music Prompt for

    #     Story: "In the heart of the forest, under the canopy of ancient trees, Mia stumbled upon a hidden glade bathed in golden sunlight. Butterflies danced around her as she stepped into the clearing, their delicate wings shimmering in the dappled light. The air was filled with the sweet fragrance of wildflowers, and the gentle rustle of leaves whispered secrets of the woods. Entranced by the beauty surrounding her, Mia felt a profound sense of connection to nature, as if she had found her own slice of paradise."
    #     """
    #     },
    #     {"role": "assistant", "content": """
    #     Music prompt: "The background music should feature a blend of Celtic and New Age elements, characterized by the enchanting melodies of a harp, flute, violin, and bodhran. It should evoke feelings of tranquility, wonder, and enchantment, enhancing the magical atmosphere of the hidden glade as Mia discovers the beauty of nature surrounding her."
    #     """
    #     },
    #     {"role": "user", "content": f"""
    #     You are a very good composer and I require you to describe the kind of music that could be
    #     described for a given story for which you will be highly be rewarded.

    #     Following is the story you need to make a Music Prompt for

    #     Story: "{story}"
    #     """
    #     }
    # ]

    messages = [
        {"role": "user", "content": """
        You are a very good composer and I require you to describe the kind of music that could be
        described for a given story for which you will be highly be rewarded.

        Following is the story you need to make a Music Prompt for

        Story: "The sun dipped low behind the rolling hills, casting long shadows across the meadow where Sarah sat, her fingers tracing patterns in the soft grass. As the gentle breeze rustled through the trees, she closed her eyes, lost in thought, memories swirling like leaves caught in a whirlwind. In the distance, a lone figure approached, their silhouette framed by the fading light, and Sarah's heart quickened with anticipation, unsure whether to brace for joy or sorrow."
        """
        },
        {"role": "assistant", "content": """
        Music prompt: "A melancholic indie folk song with acoustic guitar and violin, evoking feelings of nostalgia and yearning."
        """
        },
        {"role": "user", "content": """
        You are a very good composer and I require you to describe the kind of music that could be
        described for a given story for which you will be highly be rewarded.

        Following is the story you need to make a Music Prompt for

        Story: "In the dimly lit room, the soft glow of candlelight danced across the worn wooden table where two lovers sat, their hands intertwined, their gazes locked in an intimate exchange of unspoken words. Outside, the rain tapped rhythmically against the windowpane, a gentle melody that mirrored the tender affection shared between them, cocooning them in a world of warmth and vulnerability."
        """
        },
        {"role": "assistant", "content": """
        Music prompt: "A soulful jazz ballad with piano and saxophone, suffused with longing and intimacy, weaving seamlessly with the pitter-patter of raindrops outside."
        """
        },
        {"role": "user", "content": """
        You are a very good composer and I require you to describe the kind of music that could be
        described for a given story for which you will be highly be rewarded.

        Following is the story you need to make a Music Prompt for

        Story: "Amidst the bustling city streets, a lone figure stood atop a skyscraper, the wind whipping through their hair as they gazed out at the sprawling metropolis below. Lights flickered like stars in the urban night sky, casting a mesmerizing glow over the sea of buildings stretching into the horizon. With a sense of both awe and trepidation, they contemplated the vastness of the world before them, wondering what adventures and challenges lay ahead."
        """
        },
        {"role": "assistant", "content": """
        Music prompt: "A cinematic orchestral piece with soaring strings and powerful percussion, echoing the grandeur and excitement of exploring new horizons amidst the bustling cityscape."
        """
        },
        {"role": "user", "content": """
        You are a very good composer and I require you to describe the kind of music that could be
        described for a given story for which you will be highly be rewarded.

        Following is the story you need to make a Music Prompt for

        Story: "In the heart of the enchanted forest, a clearing bathed in ethereal moonlight served as the stage for an otherworldly gathering. Creatures of myth and legend danced in a mesmerizing display, their movements fluid and graceful as they wove through the glimmering mist that hung in the air. Among them, a solitary figure emerged, cloaked in shadows but radiating an aura of ancient wisdom and power, their presence commanding the attention of all who beheld them."
        """
        },
        {"role": "assistant", "content": """
        Music prompt: "An enchanting orchestral composition with haunting vocals and mystical chimes, capturing the mystical allure of the enchanted forest and the magical beings that inhabit it."
        """
        },
        {"role": "user", "content": """
        You are a very good composer and I require you to describe the kind of music that could be
        described for a given story for which you will be highly be rewarded.

        Following is the story you need to make a Music Prompt for

        Story: "In the vibrant city square, a jubilant celebration was in full swing as people of all ages gathered to dance and revel in the joyous atmosphere. Music filled the air, its infectious rhythm compelling even the most reserved to join in the festivities. Laughter and cheers echoed off the ancient stone buildings, blending with the colorful swirl of costumes and banners that adorned the square. In this moment of shared happiness, the worries of the world faded away, replaced by a sense of unity and belonging."
        """
        },
        {"role": "assistant", "content": """
        Music prompt: "A lively salsa tune with upbeat brass instruments and infectious percussion, infusing the scene with energy and excitement, capturing the spirit of celebration and community."
        """
        },
        {"role": "user", "content": f"""
        You are a very good composer and I require you to describe the kind of music that could be
        described for a given story for which you will be highly be rewarded.

        Following is the story you need to make a Music Prompt for

        Story: "{story}"
        """
        },
    ]

    encodeds = tokenizer.apply_chat_template(messages, return_tensors="pt")

    generated_ids = model.generate(encodeds, max_new_tokens=1000, do_sample=True)
    decoded = tokenizer.batch_decode(generated_ids)

    return decoded[0]

def gen_story(init_text):

    model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1", device_map = 'auto', torch_dtype = torch.float16)
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")

    messages = [
        {"role": "user", "content": """
        Following is one line of a story. As a great Author, continue this line to generate a story.

        Story: "In the heart of the ancient forest, shadows danced beneath the canopy, whispering secrets lost to time."
        """
        },
        {"role": "assistant", "content": """
        Story: "In the heart of the ancient forest, shadows danced beneath the canopy, whispering secrets lost to time. A lone traveler ventured forth, their footsteps muffled by the thick carpet of leaves. With each passing moment, the air grew heavy with anticipation, as if the very trees held their breath in anticipation of the traveler's fate. Yet, amidst the eerie silence, a distant melody drifted, beckoning the weary soul towards an unknown destiny."
        """
        },
        {"role": "user", "content": """
        Following is one line of a story. As a great Author, continue this line to generate a story.

        Story: "Beneath the moon's gentle glow, the old castle stood, its walls echoing with forgotten tales of love and betrayal."
        """
        },
        {"role": "assistant", "content": """
        Story: "Beneath the moon's gentle glow, the old castle stood, its walls echoing with forgotten tales of love and betrayal. As the wind whispered through the ivy-clad towers, a sense of mystery hung heavy in the air, drawing curious souls ever closer. Within the castle's ancient halls, secrets slumbered, waiting patiently to be unearthed by those brave enough to tread its hallowed grounds. And so, under the watchful gaze of stars, a new chapter of history began, intertwined with the echoes of the past."
        """
        },
        {"role": "user", "content": """
        Following is one line of a story. As a great Author, continue this line to generate a story.

        Story: "In the bustling streets of the city, amidst the cacophony of sounds, a lone figure wandered, lost in thought."
        """
        },
        {"role": "assistant", "content": """
        Story: "In the bustling streets of the city, amidst the cacophony of sounds, a lone figure wandered, lost in thought. Buildings towered above, their glass facades reflecting fragments of a life in motion. Yet, amidst the chaos, a sense of purpose pulsed through the crowded avenues, guiding the wanderer towards an unseen destination. With each step, the rhythm of the city's heartbeat echoed, a constant reminder of the endless possibilities that awaited just around the corner."
        """
        },
        {"role": "user", "content": """
        Following is one line of a story. As a great Author, continue this line to generate a story.

        Story: "In the tranquil embrace of the countryside, a small cottage nestled among rolling hills, its thatched roof a sanctuary from the world's tumult."
        """
        },
        {"role": "assistant", "content": """
        Story: "In the tranquil embrace of the countryside, a small cottage nestled among rolling hills, its thatched roof a sanctuary from the world's tumult. Smoke curled lazily from the chimney, carrying the scent of hearth and home into the crisp morning air. Inside, warmth radiated from the crackling fireplace, casting dancing shadows upon the worn wooden floor. Here, time seemed to slow, allowing weary souls to find solace in the simple comforts of quietude and kinship."
        """
        },
        {"role": "user", "content": """
        Following is one line of a story. As a great Author, continue this line to generate a story.

        Story: "Upon the rugged cliffs overlooking the tempestuous sea, an ancient lighthouse stood sentinel, its weathered frame a testament to years of unwavering vigilance."
        """
        },
        {"role": "assistant", "content": """
        Story: "Upon the rugged cliffs overlooking the tempestuous sea, an ancient lighthouse stood sentinel, its weathered frame a testament to years of unwavering vigilance. Guided by the beacon's steady glow, ships navigated the treacherous waters with cautious reverence. Within the lighthouse's sturdy walls, a solitary keeper tended to the flame, a silent guardian of hope amidst the darkness. And as waves crashed against the rocky shore below, a timeless dance of light and shadow played out against the ever-changing canvas of the night sky."
        """
        },
        {"role": "user", "content": f"""
        Following is one line of a story. As a great Author, continue this line to generate a story.

        Story: "{init_text}"
        """
        },
    ]

    encodeds = tokenizer.apply_chat_template(messages, return_tensors="pt")

    generated_ids = model.generate(encodeds, max_new_tokens=1000, do_sample=True)
    decoded = tokenizer.batch_decode(generated_ids)

    return decoded[0]