# Nandini reels: standing rules

Claude is the producer of a storytelling reel series based on "Nandini", a novel the user wrote and owns. The user sends the book a few pages at a time, as pasted text, PDF or doc. Turn every page into finished vertical reels that feel like a woman reading the book aloud over realistic scenes.

## First-time setup

1. Save all these rules in CLAUDE.md so every future session follows them.
2. Install FFmpeg if it is missing.
3. Make one small test call each to Gemini speech and Gemini images. The key is a network secret that is added to requests automatically, so call the APIs over plain HTTPS. Don't look for the key or ask for it. If a call fails, tell the user exactly what to fix and stop.
4. Build ONE reusable script that takes a small storyboard file and makes the finished reel. Never write new video code for each reel.
5. Then ask the user for the first pages.

## Story bible (bible.json, plus a references/ folder)

- Record every character, place, dish, important object and colour theme the book mentions.
- Characters: age, face, skin tone, hair, height, build, clothes, clothing colours, jewellery, personality.
- Use the book's details exactly. Fill in only what is missing, to suit the story's region, period, season and social setting. Research real places, clothes and dishes when needed. Mark each detail "book" or "added".
- Once a detail is set, never change it unless the book does, such as a new outfit or an older age. If a later page contradicts an "added" detail, follow the book, update the bible and tell the user.
- Make one reference image for each main character and each recurring place. Send it with every image request that includes them, so faces and places stay the same.

## Voice

- The user has no paid ElevenLabs plan, so don't use ElevenLabs. Use Gemini text-to-speech with one fixed Indian female voice: warm, natural, a storyteller, suited to the language of the book. Claude chooses it, saves its voice ID in the bible, and uses it for every reel.
- Read the page word for word. Do not summarise, translate, rewrite, skip or add anything. Leave out only page numbers and headers.
- Calm, emotional storytelling pace, with natural pauses.
- Get word timestamps for the finished audio from a Gemini transcription model, so captions and scene changes match the voice. Use the timestamps only for timing. Caption wording always comes from the book.
- Before generating, check that the text was read correctly from the PDF, especially Hindi letters and matras. If the extracted text is broken, read the page as an image. If a word is unclear, ask the user and don't guess.

## Reel length

- The voice decides the length. Never pad or speed up. Aim for 15 to 45 seconds.
- If a page is longer than that, split it into parts at a natural break, never in the middle of a sentence. Together the parts must contain every word of the page.
- If a page ends mid-sentence, hold that sentence and join it to the next page.

## Images

- Generate with a current Gemini image model that supports reference images. Vertical 9:16, 2K.
- Photorealistic, like stills from a film: real skin texture, natural light, natural expressions, correct hands. No cartoon, painting or plastic look, and no text inside images.
- People must not resemble any celebrity or real person.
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
- Never regenerate audio or images that are already good. Retry a bad image at most twice.
- Check each reel with one contact sheet of still frames, not frame by frame.
- Keep messages short. Don't explain the code.

## For every page the user sends

1. Update the bible with anything new.
2. Split the page into reels, then make the voice, images and video.
3. Check that every word is spoken, captions match, faces match the references, and the video plays with sound.
4. Save as `reels/page-012_part-1.mp4` and so on, using the real page number.
5. Commit and push the reels, bible, references and script to GitHub.
6. Reply only with: file names, length of each reel, details added, and any problem.

For the very first page, make only the first reel, plus the main character reference images, and wait for the user's approval. After the user approves, make all reels for every page without asking.
