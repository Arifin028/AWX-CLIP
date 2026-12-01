<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: https://ai.studio/apps/8dfc4a9c-7d1c-48dc-8e8b-e30f98fa4c09

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`


## YouTube URL to downloadable clips

The `/api/youtube/process` flow can now fetch an authorized source video on the server,
then run the existing local-video AI + FFmpeg export pipeline. Users paste a YouTube URL;
no manual attachment is required when server-side retrieval is available.

**Server prerequisites**

- Install `yt-dlp` and make it available on `PATH` (or set `YTDLP_PATH` in the environment).
- Install FFmpeg and ensure `ffmpeg` / `ffprobe` are available on `PATH`.
- Configure `GEMINI_API_KEY` as before.
- Provide adequate temporary disk space for source videos and generated exports.

Only process videos you own or are explicitly authorized to download and edit. YouTube
availability, account restrictions, regional restrictions, and platform terms may affect
whether a URL can be retrieved. This integration does not bypass DRM or private-video access.

Example setup on Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
python3 -m pip install -U yt-dlp
```

If `yt-dlp` is installed outside `PATH`, set `YTDLP_PATH=/absolute/path/to/yt-dlp`.
