with open('src/audio_pipeline.py', encoding='utf-8') as f:
    content = f.read()

old = '        command = [\n            "ffmpeg",\n            "-i",       self.video_path,\n            "-vn",\n            "-acodec",  "pcm_s16le",\n            "-ar",      str(AUDIO_SAMPLE_RATE),\n            "-ac",      "1",\n            "-y",\n            self.audio_path\n        ]'

new = '        video_abs = str(Path(self.video_path).resolve())\n        audio_abs = str(Path(self.audio_path).resolve())\n        command = [\n            "ffmpeg",\n            "-i",       video_abs,\n            "-vn",\n            "-acodec",  "pcm_s16le",\n            "-ar",      str(AUDIO_SAMPLE_RATE),\n            "-ac",      "1",\n            "-y",\n            audio_abs,\n        ]'

if old in content:
    content = content.replace(old, new)
    with open('src/audio_pipeline.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('FIXED')
else:
    print('NOT FOUND')
    for i, line in enumerate(content.splitlines()[147:175], 148):
        print(f'{i}: {repr(line)}')
