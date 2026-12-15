# Concept art job (one race at a time)

IMPORTANT, context budget: never read a full-size PNG. To look at any image run
  /home/acoliver/projects/uqm/branch-1/tmp/3d/venv/bin/python /home/acoliver/projects/uqm/branch-1/tmp/3d/races/look.py <abs path to png>
and read the printed .look.jpg instead. At most ONE regeneration per image. Do the race in this order: hero, turnaround,
plate, concept.json. RESUME: if an output already exists, look at it; keep it if it passes the checks below, otherwise
regenerate it (once).

Workspace root for tool paths: /home/acoliver/projects/uqm/branch-1 . generate_image paths are relative to it,
e.g. tmp/3d/races/<race>/hero.png. Read files with absolute paths.

For each race <r> you are given:
- tmp/3d/races/<r>/sprite_4x.png : the original 1992 comm portrait (pixel art). LOOK AT IT FIRST.
- tmp/3d/races/<r>/game_regions.png : the same portrait with boxes on the parts the game animates (eyes, mouths, limbs, glows).
- tmp/3d/races/briefs.json, key <r> : lore, documented designer inspirations, Earth-creature analogs, a material brief, features to keep.

Produce, in tmp/3d/races/<r>/ :

1. hero.png  (input_paths: [sprite_4x.png])
   Photorealistic creature-design concept of the exact creature(s) in the reference, keeping anatomy, proportions, the
   number and placement of eyes/limbs, colour scheme and the features_to_keep. Surface materials from the brief's
   material_brief / earth_analogs (real-animal skin, chitin, fur, feathers, slime...), colours true to the original
   (muted and natural rather than neon, but recognisably the same hues). Same pose, framing and setting as the
   reference. Realistic macro-photography look, cinematic lighting, shallow depth of field. No text, no frame.

2. turnaround.png  (input_paths: [hero.png])
   "Character turnaround model sheet of the exact creature in the reference image, three views side by side in one row
   on a plain pure white background, same scale and same height in every view, orthographic camera, flat even studio
   lighting, soft contact shadow only. Left panel: FRONT view (face toward camera) ... Middle panel: LEFT SIDE profile
   view facing image-left ... Right panel: BACK view ... Whole creature fully visible in every panel with margin around
   it, nothing cropped. No text, no labels."  Describe in each panel what that view must show.
   RULES: ONE individual only, even if the portrait shows several. The creature ALONE: no furniture, consoles, thrones,
   handheld devices, ropes, webs or background objects (clothing/armour/jewellery worn on the body is fine). Give the
   FULL body even if the portrait crops it (use the lore for what the rest looks like). The body must have real volume
   and depth in the side view (an earlier model came out flat when the side view was thin). Keep limbs slightly away
   from the body where natural so they separate in 3D. Same materials as hero.png.

3. plate.png  (input_paths: [sprite_4x.png])
   Photoreal 16:9-ish wide background plate of the SAME setting/environment as the reference (room, cabin, cave,
   nebula...), same colours, lighting and composition, with NO creature or character in it, used as a video backdrop
   behind a 3D model. Slightly soft focus. No text.

4. concept.json : {"prompts": {"hero": "...", "turnaround": "...", "plate": "..."},
   "profile": "wet|skin|fur|hard" (dominant surface: wet = slimy/glossy molluscs, amphibians, jelly; skin = dry hide,
   chitin, leathery; fur = fur/feathers/cloth; hard = machine/crystal/armour),
   "notes": "one or two sentences: what you changed vs the sprite and why, anything doubtful"}

CHECK each image right after generating it (via look.py). Regenerate once if: wrong number of eyes or
limbs, colours far from the original, creature cropped in the turnaround, panels not front/left-side/back, more than one
creature in the turnaround, props in the turnaround, a creature visible in the plate, text in the image.
Keep your final report short: per race, OK or the remaining problem.
