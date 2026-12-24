# Demo video: narration script

`renders/demo_video.mp4` is 2:00 long, 1920×1080 at 30 fps, with a silent audio track. All on-screen text, numbers and terminal output come from the real code:

- The test run (129 passed) was captured on 24 Dec 2026.
- The live preview (46.5 s, 4 workers) was captured the same day.
- The worked-example values are one pixel, (760, 340), traced through the final scene. The result, RGB (66, 48, 23), matches `renders/final_1280x720.png` at that pixel.

The video works without sound because the slides carry the story. To add a voice-over, read the lines below against the timings. That is about 300 words, at a calm pace of roughly 2.5 words a second. Then add the recording to the video:

```bash
ffmpeg -i renders/demo_video.mp4 -i narration.m4a -map 0:v -map 1:a -c:v copy -c:a aac -shortest renders/demo_video_voice.mp4
```

| Time | On screen | Narration | Suggested voice |
|---|---|---|---|
| 0:00–0:11 | Title, then the pixel circled on the brass ball | This is our ray tracer, written from scratch in Python by eight students. To show how it works, we follow one pixel of our final render, on the edge of the brass ball. | Member 8 |
| 0:11–0:26 | The six steps appear one by one | The camera turns the pixel into a ray. Its nearest hit is the brass sphere. Shadow rays find all three lights visible. Phong lighting gives a dark gold, and a mirror bounce picks up the calabash. The answer matches our image exactly. | Member 8 |
| 0:26–0:36 | `python -m pytest -q`: 129 passed | Every module has tests. Running pytest on the whole project, all 129 pass in about ten seconds. | Member 8 |
| 0:36–0:41 | Camera slide | Member 1’s camera maps each pixel centre to a ray direction. | Member 1 |
| 0:41–0:46 | Spheres and planes | Member 2 solves for where a ray meets a sphere or a plane. | Member 2 |
| 0:46–0:51 | Triangles and OBJ | Member 3 added triangles and an OBJ loader; the djembe is our own mesh. | Member 3 |
| 0:51–0:56 | Phong and shadows | Member 4’s Phong lighting only counts lights that a shadow ray can reach. | Member 4 |
| 0:56–1:01 | Reflection and refraction | Member 5’s recursion adds mirror reflection and glass refraction. | Member 5 |
| 1:01–1:06 | Sampling | Member 6 averages several rays per pixel to smooth jagged edges. | Member 6 |
| 1:06–1:11 | BVH | Member 7’s BVH makes intersection tests about fifteen times faster. | Member 7 |
| 1:11–1:16 | Integration | One shared renderer runs it all in parallel, with identical output for any number of workers. | Member 8 |
| 1:16–1:27 | Final scene, slow zoom | Our final scene is a Ghanaian still life: a calabash with oranges, a djembe, kola nuts, a brass mirror ball and a glass ball. It is 1280 by 720 and took 47 minutes. | Member 8 |
| 1:27–1:38 | 48-frame animation at half speed, forward and back | The 48-frame animation swings the camera around the table. Watch the reflections move. | Member 8 |
| 1:38–1:52 | Live preview command, then before and after | In class, you choose the materials. One command turns the oranges green and the wall blue, and a preview renders in under a minute. | Member 8 |
| 1:52–2:00 | Limits, then closing slide | Next, we would let light through glass and speed up the Python. Thank you for watching. | Member 8 |

To give every member a voice, each member records their own row. The Member 1–7 lines are each one sentence, so a phone recording is enough.
