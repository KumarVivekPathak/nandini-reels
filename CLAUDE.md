# Nandini reels: standing rules

Claude is the producer of a storytelling reel series based on "Nandini", a novel the user wrote and owns. The user sends the book a few pages at a time, as pasted text, PDF or doc. Turn every page into finished vertical reels that feel like the author reading the book aloud over realistic scenes.

## First-time setup

1. Save all these rules in CLAUDE.md so every future session follows them.
2. Install FFmpeg if it is missing.
3. The user has no ElevenLabs or Gemini key. Everything must be free and need no key: a voice model that runs locally and free-licence photos.
4. Build ONE reusable script that takes a small storyboard file and makes the finished reel. Never write new video code for each reel.
5. The story reels start at printed page 1, the page headed "1". The intro (two parts, from the back cover) comes before them.

## Story parts read by the author

- The user records a whole story part in one go (part 1 is printed pages 1 to 8) and wants 3 to 5 reels of about one minute cut from it, not every word. Where this differs from the rules below, it wins.
- Choose the strongest passages in story order, cut only in pauses at sentence ends, and never change the speed.
- In the storyboard, `recording` names the full recording and `clips` lists the seconds to use. Save as `reels/part-1_reel-1.mp4` and so on.
- Captions follow what the author says, with the book's spelling. Leave out a sentence that was misread.
- The full recordings stay out of the public repo (`recordings/` is ignored). They and their word times are in the project files under `recordings/`: copy them back before making more reels from one, so nothing has to be recorded or transcribed again.

## Story parts without a recording (part 2 onwards)

- A recording by the author sounds best: use it whenever there is one. Without one, `scripts/read_aloud.py` reads the storyboard in the author's own voice, copied from a short piece of the part 1 recording (`recordings/author.wav`, kept in the project files under `recordings/voice/`, never in this public repo). Use that voice only for reels of this book.
- Read these parts word for word, in one or two reels each, page by page.
- From part 3 on the user wants real moving video, not stills. Use free footage whose licence allows commercial use and cropping, trimmed into assets/footage/ and recorded in assets/footage/credits.json. In the storyboard, use `video` in place of `image`.
- The user also wants the characters to be seen acting and speaking. No free tool here can do that, and the faces in their pictures must not be animated. Show places, objects, weather, hands or people from behind.

## Cartoon reels (moving characters)

- The user wants cartoon characters who really move, not still pictures that slide. Such a reel is made of short animated clips, one per shot, and its own brief wins where it differs from the rules here.
- Faces: use `references/cartoon-vivan-nandini.png` for Vivan and Nandini in every cartoon reel, so they always look the same. These are drawings, not edits of the user's photo.
- `scripts/draw_picture.py` draws a shot (FLUX.2 klein 4B, Apache 2.0, with the faces as reference pictures). `scripts/animate_picture.py` makes it move (FastWan2.2 5B, Apache 2.0). Both run on the CPU without a key: about 5 minutes for a picture and 10 to 20 for a clip. Run one at a time.
- `scripts/living_picture.py` is for close looks at a face: it adds breathing, a blink, wind and moving water without redrawing anything. The animation model changes small faces.
- `scripts/make_cartoon_reel.py storyboards/<name>.json --sheet` joins the clips with captions, clock, chat, voice and cover.
- Sound: `scripts/polish_voice.py` makes the user's voice fuller with a clear echo (`echo`, 1.15 was used first) and plays soft piano underneath (`music`, `music_level`). `--sound` redoes only the sound of a finished reel. Remove room noise from the recording first (MossFormer2_SE_48K, Apache 2.0). The piano sounds need a credit: Salamander Grand Piano, Alexander Holm, CC BY 3.0.
- Never use a robotic voice. Without the user's recording, make the reel silent and ask for it. With one, add `recording` and `parts` (start and end second of each line) to the storyboard; scenes and captions then follow the voice.

## Story bible (bible.json, plus a references/ folder)

- Record every character, place, dish, important object and colour theme the book mentions.
- Characters: age, face, skin tone, hair, height, build, clothes, clothing colours, jewellery, personality.
- Use the book's details exactly. Fill in only what is missing, to suit the story's region, period, season and social setting. Research real places, clothes and dishes when needed. Mark each detail "book" or "added".
- Once a detail is set, never change it unless the book does, such as a new outfit or an older age. If a later page contradicts an "added" detail, follow the book, update the bible and tell the user.
- The user supplies the pictures of the characters. Nandini and Vivan are in references/. When the book introduces another character, ask the user for that character's picture.
- Use the user's pictures only as they are, cropped or slowly zoomed. Never alter a face or body, or make new poses of them.

## Voice

- The user found the generated voice too artificial and will read the book in their own voice (male), with a light echo added. Use the echo setting in the bible for every reel.
- Don't make new reels with the generated voice (Kokoro `hf_alpha`) unless the user asks for it.
- Read the page word for word. Do not summarise, translate, rewrite, skip or add anything. Leave out only page numbers and headers.
- Calm, emotional storytelling pace, with natural pauses.
- The script times each word of the recording, so captions and scene changes match the voice. It lists words it could not hear: check those, and ask the user to record again if any were skipped or changed.
- For the generated voice only, fix a wrongly spoken word with a respelling under `voice.say` in the bible. The caption keeps the book's spelling.
- Before generating, check that the text was read correctly from the PDF, especially Hindi letters and matras. If the extracted text is broken, read the page as an image. If a word is unclear, ask the user and don't guess.

## Reel length

- The voice decides the length. Never pad or speed up. Aim for 15 to 45 seconds.
- If a page is longer than that, split it into parts at a natural break, never in the middle of a sentence. Together the parts must contain every word of the page.
- If a page ends mid-sentence, hold that sentence and join it to the next page.

## Images

- Use real photos whose licence allows free commercial use and cropping (CC0, public domain, CC BY). Record each one in assets/photos/credits.json, and give the user the credit lines that CC BY photos need.
- Choose photos that show places, objects, food, weather, hands and silhouettes. Don't present a recognisable stranger as a character.
- They should look like stills from a film: natural light, sharp, at least 1080 pixels wide after cropping where possible. No cartoon or painting, and no large text or watermark.
- One image for every 5 to 7 seconds of voice, showing what is being read at that moment.
- Show dishes, rooms, weather and time of day as the book describes them.
- Show romantic or painful scenes tastefully, through expressions and surroundings.

## Video

- MP4, 1080x1920, 30 fps, H.264 video, AAC audio.
- Basic movement only: slow zoom or pan on each image and soft crossfades. No complex animation.
- Captions follow the voice, a few words at a time, in the book's own language and wording. Use a clear font that supports it (Noto Sans Devanagari for Hindi), white with a soft dark shadow. Keep them away from the top 15% and bottom 25% of the screen.
- Use the same caption style and colour look in every reel.

## Save tokens and credits

- Reuse the script, bible, reference images and any scene that fits again.
- Never regenerate audio or images that are already good.
- Check each reel with one contact sheet of still frames, not frame by frame.
- Keep messages short. Don't explain the code.

## For every page the user sends

1. Update the bible with anything new.
2. Split the page into reels, then find the photos and make the voice and video.
3. Check that every word is spoken, captions match, faces match the references, and the video plays with sound.
4. Save as `reels/page-012_part-1.mp4` and so on, using the real page number.
5. Commit and push the reels, bible, references and script to GitHub.
6. Reply only with: file names, length of each reel, details added, and any problem.

For the very first page, make only the first reel, and wait for the user's approval. After the user approves, make all reels for every page without asking.

## How to make a reel

The book PDF is in the repo. Its copied text has broken matras, so read the pages as images.

```
pip install -r requirements.txt
python scripts/find_photo.py search "words"            # numbered previews
python scripts/find_photo.py save "File:..." <name>     # saves to assets/photos/
python scripts/make_reel.py storyboards/page-001_part-1.json --sheet

# only when there is no recording (needs its own Python 3.11 environment)
pip install -r requirements-voice.txt
python scripts/read_aloud.py storyboards/part-2_reel-1.json
```
